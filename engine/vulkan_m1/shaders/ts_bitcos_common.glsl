// Lossless BITCOS 1-plane ternary matrix decode helpers — Coalesced-SLM fast path:
//   - Coalesced per-row-pair bursts for nz bitmaps, packed fp16 scales, and compacted signs into SLM
//   - 1-shot 32-lane (or dual 16-lane for K<=512) XOR-shuffle prefix sum per chunk (0 shuffles in inner loop!)
//   - Branchless parallel 4-trit decode (0 serial shifts, 0 ternary selects, 0 bank conflicts)
//   - Subgroup-32 (Pascal) and subgroup-64 (Adreno 840) safe, 0-ULP bit-exact with ptq1_0's fma(dot(t, x) - s, d, acc).
//
// Matrix layout (all little-endian uint32 words from `mat_base`, K % 256 == 0, nb = K / 128 even):
//   word[0]                    : proj_words = byte_len / 4
//   word[1 .. 1 + n_rows]      : row_sign_bit[0..n_rows-1]
//   nz_base   = mat_base + 1 + n_rows                  (n_rows * nb * 4 words, linear 128-bit bitmap/block)
//   sc_base   = nz_base + n_rows * nb * 4              (n_rows * (nb / 2) words, packed fp16 scale pairs)
//   sign_base = sc_base + n_rows * (nb / 2)            ((total_nnz >> 5) + 2 words; +2 zero sentinel words)
//
// Requires caller to define TS_LOAD_W(BUF, IDX), include common.glsl (GL_KHR_shader_subgroup_shuffle),
// and keep workgroup control flow uniform when calling rows4_dot_bc / run_mb_bc_2rows (no divergent early return).

#ifndef TS_BC_NUM_HALVES
#define TS_BC_NUM_HALVES 2
#endif

// Per-32-lane-half staging for 2 rows x up to 16 blocks (2048 weights): 3,360 B total for 2 halves.
shared uint  sh_bc_nz[TS_BC_NUM_HALVES][128];
shared uint  sh_bc_sb[TS_BC_NUM_HALVES][128];
shared float sh_bc_sc[TS_BC_NUM_HALVES][32];
shared uint  sh_bc_sg[TS_BC_NUM_HALVES][132];

// 32-lane exclusive prefix sum within each 32-lane half (safe on both sg32 and sg64: XOR masks <= 16 never cross 32).
uint bc_excl_scan32(uint val, uint lane, out uint total) {
    uint s = val;
    uint excl = 0u;
    uint p = subgroupShuffleXor(s, 1u);
    if ((lane & 1u) != 0u) excl += p;
    s += p;
    p = subgroupShuffleXor(s, 2u);
    if ((lane & 2u) != 0u) excl += p;
    s += p;
    p = subgroupShuffleXor(s, 4u);
    if ((lane & 4u) != 0u) excl += p;
    s += p;
    p = subgroupShuffleXor(s, 8u);
    if ((lane & 8u) != 0u) excl += p;
    s += p;
    p = subgroupShuffleXor(s, 16u);
    if ((lane & 16u) != 0u) excl += p;
    s += p;
    total = s;
    return excl;
}

// Branchless parallel decode of 4 trits in {0.0, 1.0, 2.0} from 4-bit nz mask and compacted sign bits.
vec4 bc_decode4(uint nz4, uint sbits) {
    uint b0 = nz4 & 1u;
    uint b1 = (nz4 >> 1u) & 1u;
    uint b2 = (nz4 >> 2u) & 1u;
    uint b3 = nz4 >> 3u;
    uint p2 = b0 + b1;
    uint p3 = p2 + b2;
    uint t0 = 1u - b0 + ((b0 & sbits) << 1u);
    uint t1 = 1u - b1 + ((b1 & (sbits >> b0)) << 1u);
    uint t2 = 1u - b2 + ((b2 & (sbits >> p2)) << 1u);
    uint t3 = 1u - b3 + ((b3 & (sbits >> p3)) << 1u);
    return vec4(float(t0), float(t1), float(t2), float(t3));
}

// Coalesced stage of 2 rows (Row A at offsets 0/0/0, Row B at offsets 64/16/66) for CHUNK_NB <= 16 blocks (even).
// Advances SBITA and SBITB by the staged chunk's nonzero counts.
#define TS_BC_STAGE_PAIR_CHUNK(BUF, NZ_PA, NZ_PB, SC_PA, SC_PB, BLK0, CHUNK_NB, SBITA, SBITB, SIGN_BASE, HID, LANE) \
    {                                                                                                               \
        uint _nw = (CHUNK_NB) << 2u;                                                                                \
        uint _sc_cnt = (CHUNK_NB) >> 1u;                                                                            \
        uint _b_nz = (BLK0) << 2u;                                                                                  \
        uint _b_sc = (BLK0) >> 1u;                                                                                  \
        if (_nw <= 16u) {                                                                                           \
            uint _sub = (LANE) & 15u;                                                                               \
            bool _hi = ((LANE) >= 16u);                                                                             \
            uint _nz_w = (_sub < _nw) ? TS_LOAD_W(BUF, (_hi ? (NZ_PB) : (NZ_PA)) + _b_nz + _sub) : 0u;              \
            uint _s = uint(bitCount(_nz_w));                                                                        \
            uint _excl = 0u;                                                                                        \
            uint _p = subgroupShuffleXor(_s, 1u); if (((LANE) & 1u) != 0u) _excl += _p; _s += _p;                   \
            _p = subgroupShuffleXor(_s, 2u);      if (((LANE) & 2u) != 0u) _excl += _p; _s += _p;                   \
            _p = subgroupShuffleXor(_s, 4u);      if (((LANE) & 4u) != 0u) _excl += _p; _s += _p;                   \
            _p = subgroupShuffleXor(_s, 8u);      if (((LANE) & 8u) != 0u) _excl += _p; _s += _p;                   \
            uint _other = subgroupShuffleXor(_s, 16u);                                                              \
            uint _totA = _hi ? _other : _s;                                                                         \
            uint _totB = _hi ? _s : _other;                                                                         \
            if (_sub < _nw) {                                                                                       \
                if (!_hi) {                                                                                         \
                    sh_bc_nz[HID][_sub] = _nz_w;                                                                    \
                    sh_bc_sb[HID][_sub] = ((SBITA) & 31u) + _excl;                                                  \
                } else {                                                                                            \
                    sh_bc_nz[HID][64u + _sub] = _nz_w;                                                              \
                    sh_bc_sb[HID][64u + _sub] = ((SBITB) & 31u) + _excl;                                            \
                }                                                                                                   \
            }                                                                                                       \
            if (_sub < _sc_cnt) {                                                                                   \
                vec2 _ds = unpackHalf2x16(TS_LOAD_W(BUF, (_hi ? (SC_PB) : (SC_PA)) + _b_sc + _sub));                \
                uint _sd = (_hi ? 16u : 0u) + (_sub << 1u);                                                         \
                sh_bc_sc[HID][_sd] = _ds.x;                                                                         \
                sh_bc_sc[HID][_sd + 1u] = _ds.y;                                                                    \
            }                                                                                                       \
            uint _swA0 = (SBITA) >> 5u;                                                                             \
            uint _n_swA = (((SBITA) + _totA) >> 5u) - _swA0 + 2u;                                                   \
            if ((LANE) < _n_swA) {                                                                                  \
                sh_bc_sg[HID][LANE] = TS_LOAD_W(BUF, (SIGN_BASE) + _swA0 + (LANE));                                 \
            }                                                                                                       \
            uint _swB0 = (SBITB) >> 5u;                                                                             \
            uint _n_swB = (((SBITB) + _totB) >> 5u) - _swB0 + 2u;                                                   \
            if ((LANE) < _n_swB) {                                                                                  \
                sh_bc_sg[HID][66u + (LANE)] = TS_LOAD_W(BUF, (SIGN_BASE) + _swB0 + (LANE));                         \
            }                                                                                                       \
            SBITA += _totA;                                                                                         \
            SBITB += _totB;                                                                                         \
        } else {                                                                                                    \
            uint _i0 = (LANE) << 1u;                                                                                \
            uint _i1 = _i0 + 1u;                                                                                    \
            {                                                                                                       \
                uint _nz0 = (_i0 < _nw) ? TS_LOAD_W(BUF, (NZ_PA) + _b_nz + _i0) : 0u;                               \
                uint _nz1 = (_i1 < _nw) ? TS_LOAD_W(BUF, (NZ_PA) + _b_nz + _i1) : 0u;                               \
                uint _c0 = uint(bitCount(_nz0));                                                                    \
                uint _c1 = uint(bitCount(_nz1));                                                                    \
                uint _totA;                                                                                         \
                uint _exA = bc_excl_scan32(_c0 + _c1, (LANE), _totA);                                               \
                if (_i0 < _nw) {                                                                                    \
                    sh_bc_nz[HID][_i0] = _nz0;                                                                      \
                    sh_bc_sb[HID][_i0] = ((SBITA) & 31u) + _exA;                                                    \
                }                                                                                                   \
                if (_i1 < _nw) {                                                                                    \
                    sh_bc_nz[HID][_i1] = _nz1;                                                                      \
                    sh_bc_sb[HID][_i1] = ((SBITA) & 31u) + _exA + _c0;                                              \
                }                                                                                                   \
                if ((LANE) < _sc_cnt) {                                                                             \
                    vec2 _ds = unpackHalf2x16(TS_LOAD_W(BUF, (SC_PA) + _b_sc + (LANE)));                            \
                    sh_bc_sc[HID][(LANE) << 1u] = _ds.x;                                                            \
                    sh_bc_sc[HID][((LANE) << 1u) + 1u] = _ds.y;                                                     \
                }                                                                                                   \
                uint _swA0 = (SBITA) >> 5u;                                                                         \
                uint _n_swA = (((SBITA) + _totA) >> 5u) - _swA0 + 2u;                                               \
                for (uint _si = (LANE); _si < _n_swA; _si += 32u) {                                                 \
                    sh_bc_sg[HID][_si] = TS_LOAD_W(BUF, (SIGN_BASE) + _swA0 + _si);                                 \
                }                                                                                                   \
                SBITA += _totA;                                                                                     \
            }                                                                                                       \
            {                                                                                                       \
                uint _nz0 = (_i0 < _nw) ? TS_LOAD_W(BUF, (NZ_PB) + _b_nz + _i0) : 0u;                               \
                uint _nz1 = (_i1 < _nw) ? TS_LOAD_W(BUF, (NZ_PB) + _b_nz + _i1) : 0u;                               \
                uint _c0 = uint(bitCount(_nz0));                                                                    \
                uint _c1 = uint(bitCount(_nz1));                                                                    \
                uint _totB;                                                                                         \
                uint _exB = bc_excl_scan32(_c0 + _c1, (LANE), _totB);                                               \
                if (_i0 < _nw) {                                                                                    \
                    sh_bc_nz[HID][64u + _i0] = _nz0;                                                                \
                    sh_bc_sb[HID][64u + _i0] = ((SBITB) & 31u) + _exB;                                              \
                }                                                                                                   \
                if (_i1 < _nw) {                                                                                    \
                    sh_bc_nz[HID][64u + _i1] = _nz1;                                                                \
                    sh_bc_sb[HID][64u + _i1] = ((SBITB) & 31u) + _exB + _c0;                                        \
                }                                                                                                   \
                if ((LANE) < _sc_cnt) {                                                                             \
                    vec2 _ds = unpackHalf2x16(TS_LOAD_W(BUF, (SC_PB) + _b_sc + (LANE)));                            \
                    sh_bc_sc[HID][16u + ((LANE) << 1u)] = _ds.x;                                                    \
                    sh_bc_sc[HID][16u + ((LANE) << 1u) + 1u] = _ds.y;                                               \
                }                                                                                                   \
                uint _swB0 = (SBITB) >> 5u;                                                                         \
                uint _n_swB = (((SBITB) + _totB) >> 5u) - _swB0 + 2u;                                               \
                for (uint _si = (LANE); _si < _n_swB; _si += 32u) {                                                 \
                    sh_bc_sg[HID][66u + _si] = TS_LOAD_W(BUF, (SIGN_BASE) + _swB0 + _si);                           \
                }                                                                                                   \
                SBITB += _totB;                                                                                     \
            }                                                                                                       \
        }                                                                                                           \
    }

#define TS_BC_DECODE_SLM_ROW(HID, ROFF, SCOFF, SGOFF, B, W_IDX, B_OFF, PMASK, OUT_T, OUT_D) \
    {                                                                                       \
        uint _slot = (ROFF) + ((B) << 2u) + (W_IDX);                                        \
        uint _nz = sh_bc_nz[HID][_slot];                                                    \
        uint _ms = sh_bc_sb[HID][_slot] + uint(bitCount(_nz & (PMASK)));                    \
        uint _sw = _ms >> 5u;                                                               \
        uint _so = _ms & 31u;                                                               \
        uint _sbits = sh_bc_sg[HID][(SGOFF) + _sw] >> _so;                                  \
        if (_so > 28u) {                                                                    \
            _sbits |= sh_bc_sg[HID][(SGOFF) + _sw + 1u] << (32u - _so);                     \
        }                                                                                   \
        OUT_T = bc_decode4((_nz >> (B_OFF)) & 15u, _sbits);                                 \
        OUT_D = sh_bc_sc[HID][(SCOFF) + (B)];                                               \
    }

#ifdef TS_BITCOS_MB
#define TS_MB_BC_2ROWS_BODY(CNT, BUF)                                                                \
    uint hid = gl_LocalInvocationID.x >> 5u;                                                         \
    uint nb4 = nb * 4u;                                                                              \
    uint sc_rw = nb >> 1u;                                                                           \
    uint nz_base = mat_base + 1u + n_rows;                                                           \
    uint sc_base = nz_base + n_rows * nb4;                                                           \
    uint sign_base = sc_base + n_rows * sc_rw;                                                       \
    uint nz_p0 = nz_base + row0 * nb4;                                                               \
    uint nz_p1 = nz_base + row1 * nb4;                                                               \
    uint sc_p0 = sc_base + row0 * sc_rw;                                                             \
    uint sc_p1 = sc_base + row1 * sc_rw;                                                             \
    uint sbit0 = TS_LOAD_W(BUF, mat_base + 1u + row0);                                               \
    uint sbit1 = TS_LOAD_W(BUF, mat_base + 1u + row1);                                               \
    uint w_idx = lane >> 3u;                                                                         \
    uint b_off = (lane & 7u) << 2u;                                                                  \
    uint pmask = (1u << b_off) - 1u;                                                                 \
    for (uint blk0 = 0u; blk0 < nb; blk0 += 16u) {                                                   \
        uint chunk_nb = min(16u, nb - blk0);                                                         \
        TS_BC_STAGE_PAIR_CHUNK(BUF, nz_p0, nz_p1, sc_p0, sc_p1, blk0, chunk_nb, sbit0, sbit1, sign_base, hid, lane) \
        barrier();                                                                                   \
        for (uint b = 0u; b < chunk_nb; ++b) {                                                       \
            uint blk = blk0 + b;                                                                     \
            uint xoff = blk * 32u + lane;                                                            \
            vec4 x0 = X4[xb0 + xoff]; float s0 = (x0.x + x0.y) + (x0.z + x0.w);                      \
            vec4 x1 = (CNT >= 2u) ? X4[xb1 + xoff] : vec4(0.0); float s1 = (CNT >= 2u) ? ((x1.x + x1.y) + (x1.z + x1.w)) : 0.0; \
            vec4 x2 = (CNT >= 3u) ? X4[xb2 + xoff] : vec4(0.0); float s2 = (CNT >= 3u) ? ((x2.x + x2.y) + (x2.z + x2.w)) : 0.0; \
            vec4 x3 = (CNT >= 4u) ? X4[xb3 + xoff] : vec4(0.0); float s3 = (CNT >= 4u) ? ((x3.x + x3.y) + (x3.z + x3.w)) : 0.0; \
            {                                                                                        \
                vec4 t; float d;                                                                     \
                TS_BC_DECODE_SLM_ROW(hid, 0u, 0u, 0u, b, w_idx, b_off, pmask, t, d)                  \
                a0 = fma(dot(t, x0) - s0, d, a0);                                                    \
                if (CNT >= 2u) a1 = fma(dot(t, x1) - s1, d, a1);                                     \
                if (CNT >= 3u) a2 = fma(dot(t, x2) - s2, d, a2);                                     \
                if (CNT >= 4u) a3 = fma(dot(t, x3) - s3, d, a3);                                     \
            }                                                                                        \
            {                                                                                        \
                vec4 t; float d;                                                                     \
                TS_BC_DECODE_SLM_ROW(hid, 64u, 16u, 66u, b, w_idx, b_off, pmask, t, d)               \
                b0 = fma(dot(t, x0) - s0, d, b0);                                                    \
                if (CNT >= 2u) b1 = fma(dot(t, x1) - s1, d, b1);                                     \
                if (CNT >= 3u) b2 = fma(dot(t, x2) - s2, d, b2);                                     \
                if (CNT >= 4u) b3 = fma(dot(t, x3) - s3, d, b3);                                     \
            }                                                                                        \
        }                                                                                            \
        if (blk0 + 16u < nb) barrier();                                                              \
    }

void run_mb_bc_2rows(uint mat_base, uint n_rows, uint row0, uint row1, uint nb, uint buf_id, uint cnt, uint lane,
                     uint xb0, uint xb1, uint xb2, uint xb3,
                     out float a0, out float a1, out float a2, out float a3,
                     out float b0, out float b1, out float b2, out float b3) {
    a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0;
    b0 = 0.0; b1 = 0.0; b2 = 0.0; b3 = 0.0;
    if (cnt == 4u) {
        if (buf_id == 0u) { TS_MB_BC_2ROWS_BODY(4u, 0u) } else if (buf_id == 1u) { TS_MB_BC_2ROWS_BODY(4u, 1u) } else if (buf_id == 3u) { TS_MB_BC_2ROWS_BODY(4u, 3u) } else { TS_MB_BC_2ROWS_BODY(4u, 2u) }
    } else if (cnt == 3u) {
        if (buf_id == 0u) { TS_MB_BC_2ROWS_BODY(3u, 0u) } else if (buf_id == 1u) { TS_MB_BC_2ROWS_BODY(3u, 1u) } else if (buf_id == 3u) { TS_MB_BC_2ROWS_BODY(3u, 3u) } else { TS_MB_BC_2ROWS_BODY(3u, 2u) }
    } else if (cnt == 2u) {
        if (buf_id == 0u) { TS_MB_BC_2ROWS_BODY(2u, 0u) } else if (buf_id == 1u) { TS_MB_BC_2ROWS_BODY(2u, 1u) } else if (buf_id == 3u) { TS_MB_BC_2ROWS_BODY(2u, 3u) } else { TS_MB_BC_2ROWS_BODY(2u, 2u) }
    } else {
        if (buf_id == 0u) { TS_MB_BC_2ROWS_BODY(1u, 0u) } else if (buf_id == 1u) { TS_MB_BC_2ROWS_BODY(1u, 1u) } else if (buf_id == 3u) { TS_MB_BC_2ROWS_BODY(1u, 3u) } else { TS_MB_BC_2ROWS_BODY(1u, 2u) }
    }
}
#endif
