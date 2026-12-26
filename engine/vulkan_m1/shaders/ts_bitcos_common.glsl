// Lossless BITCOS 1-plane ternary matrix decode helpers (1 nz load + 2 XOR shuffles per block,
// subgroup-32 and subgroup-64 safe, no base-3 math, 0-ULP bit-exact with ptq1_0's fma(dot(t, x) - s, d, acc)).
//
// Matrix layout (all little-endian uint32 words from `mat_base`, K % 256 == 0, nb = K / 128 even):
//   word[0]                    : proj_words = byte_len / 4
//   word[1 .. 1 + n_rows]      : row_sign_bit[0..n_rows-1]
//   nz_base   = mat_base + 1 + n_rows                  (n_rows * nb * 4 words, linear 128-bit bitmap/block)
//   sc_base   = nz_base + n_rows * nb * 4              (n_rows * (nb / 2) words, packed fp16 scale pairs)
//   sign_base = sc_base + n_rows * (nb / 2)            ((total_nnz >> 5) + 2 words; +2 zero sentinel words)
//
// Requires caller to define TS_LOAD_W(BUF, IDX) and include common.glsl (GL_KHR_shader_subgroup_shuffle).

#ifdef TS_SCALE_CB8
#define TS_BC_LOAD_SCALE(BUF, SC_BASE, SC_ROW_OFF, BLK, OUT_D)                                       \
    {                                                                                                \
        uint _sci = (SC_ROW_OFF) + (BLK);                                                            \
        uint _scw = TS_LOAD_W(BUF, (SC_BASE) + (_sci >> 2u));                                        \
        OUT_D = CB[(pc.cb_layer << 9u) + ((_scw >> ((_sci & 3u) << 3u)) & 0xFFu)];                   \
    }
#else
#define TS_BC_LOAD_SCALE(BUF, SCP, _UNUSED_RO, BLK, OUT_D)                                           \
    {                                                                                                \
        uint _scw = TS_LOAD_W(BUF, (SCP) + ((BLK) >> 1u));                                           \
        OUT_D = unpackHalf2x16((((BLK) & 1u) != 0u) ? (_scw >> 16u) : _scw).x;                       \
    }
#endif

#define TS_BC_DECODE_ROW_BLK(BUF, NZP, SCP, SC_RO, BLK, SBIT, SIGN_BASE, W_IDX, B_OFF, PMASK, OUT_T, OUT_D) \
    {                                                                                                \
        uint _my_nz = TS_LOAD_W(BUF, (NZP) + (W_IDX));                                               \
        uint _c_own = bitCount(_my_nz);                                                              \
        uint _c_pair = subgroupShuffleXor(_c_own, 8u);                                               \
        uint _pair_sum = _c_own + _c_pair;                                                           \
        uint _other_pair = subgroupShuffleXor(_pair_sum, 16u);                                       \
        uint _pre = ((((W_IDX) & 1u) != 0u) ? _c_pair : 0u) + (((W_IDX) >= 2u) ? _other_pair : 0u);  \
        uint _my_sbit = (SBIT) + _pre + bitCount(_my_nz & (PMASK));                                  \
        (SBIT) += _pair_sum + _other_pair;                                                           \
        uint _nz4 = (_my_nz >> (B_OFF)) & 15u;                                                       \
        uint _sw_idx = _my_sbit >> 5u;                                                               \
        uint _sb_off = _my_sbit & 31u;                                                               \
        uint _sbits = TS_LOAD_W(BUF, (SIGN_BASE) + _sw_idx) >> _sb_off;                              \
        if (_sb_off > 28u) {                                                                         \
            _sbits |= TS_LOAD_W(BUF, (SIGN_BASE) + _sw_idx + 1u) << (32u - _sb_off);                 \
        }                                                                                            \
        uint _b0 = _nz4 & 1u;                                                                        \
        float _t0 = (_b0 == 0u) ? 1.0 : (((_sbits & 1u) != 0u) ? 2.0 : 0.0);                         \
        _sbits >>= _b0;                                                                              \
        uint _b1 = (_nz4 >> 1u) & 1u;                                                                \
        float _t1 = (_b1 == 0u) ? 1.0 : (((_sbits & 1u) != 0u) ? 2.0 : 0.0);                         \
        _sbits >>= _b1;                                                                              \
        uint _b2 = (_nz4 >> 2u) & 1u;                                                                \
        float _t2 = (_b2 == 0u) ? 1.0 : (((_sbits & 1u) != 0u) ? 2.0 : 0.0);                         \
        _sbits >>= _b2;                                                                              \
        uint _b3 = (_nz4 >> 3u) & 1u;                                                                \
        float _t3 = (_b3 == 0u) ? 1.0 : (((_sbits & 1u) != 0u) ? 2.0 : 0.0);                         \
        OUT_T = vec4(_t0, _t1, _t2, _t3);                                                            \
        TS_BC_LOAD_SCALE(BUF, SCP, SC_RO, BLK, OUT_D)                                                \
    }

#ifdef TS_BITCOS_MB
#ifdef TS_SCALE_CB8
#define TS_MB_BC_SC_INIT                                                                             \
    uint sign_base = sc_base + ((n_rows * nb + 3u) >> 2u);                                           \
    uint sc_p0 = sc_base;                                                                            \
    uint sc_p1 = sc_base;                                                                            \
    uint sc_ro0 = row0 * nb;                                                                         \
    uint sc_ro1 = row1 * nb;
#else
#define TS_MB_BC_SC_INIT                                                                             \
    uint sc_rw = nb >> 1u;                                                                           \
    uint sign_base = sc_base + n_rows * sc_rw;                                                       \
    uint sc_p0 = sc_base + row0 * sc_rw;                                                             \
    uint sc_p1 = sc_base + row1 * sc_rw;                                                             \
    uint sc_ro0 = 0u;                                                                                \
    uint sc_ro1 = 0u;
#endif

#define TS_MB_BC_2ROWS_BODY(CNT, BUF)                                                                \
    uint nb4 = nb * 4u;                                                                              \
    uint nz_base = mat_base + 1u + n_rows;                                                           \
    uint sc_base = nz_base + n_rows * nb4;                                                           \
    TS_MB_BC_SC_INIT                                                                                 \
    uint nz_p0 = nz_base + row0 * nb4;                                                               \
    uint nz_p1 = nz_base + row1 * nb4;                                                               \
    uint sbit0 = TS_LOAD_W(BUF, mat_base + 1u + row0);                                               \
    uint sbit1 = TS_LOAD_W(BUF, mat_base + 1u + row1);                                               \
    uint w_idx = lane >> 3u;                                                                         \
    uint b_off = (lane & 7u) << 2u;                                                                  \
    uint pmask = (1u << b_off) - 1u;                                                                 \
    for (uint blk = 0u; blk < nb; ++blk) {                                                           \
        uint xoff = blk * 32u + lane;                                                                \
        vec4 x0 = X4[xb0 + xoff]; float s0 = (x0.x + x0.y) + (x0.z + x0.w);                          \
        vec4 x1 = (CNT >= 2u) ? X4[xb1 + xoff] : vec4(0.0); float s1 = (CNT >= 2u) ? ((x1.x + x1.y) + (x1.z + x1.w)) : 0.0; \
        vec4 x2 = (CNT >= 3u) ? X4[xb2 + xoff] : vec4(0.0); float s2 = (CNT >= 3u) ? ((x2.x + x2.y) + (x2.z + x2.w)) : 0.0; \
        vec4 x3 = (CNT >= 4u) ? X4[xb3 + xoff] : vec4(0.0); float s3 = (CNT >= 4u) ? ((x3.x + x3.y) + (x3.z + x3.w)) : 0.0; \
        uint bo = blk * 4u;                                                                          \
        {                                                                                            \
            vec4 t; float d;                                                                         \
            TS_BC_DECODE_ROW_BLK(BUF, nz_p0 + bo, sc_p0, sc_ro0, blk, sbit0, sign_base, w_idx, b_off, pmask, t, d) \
            a0 = fma(dot(t, x0) - s0, d, a0);                                                        \
            if (CNT >= 2u) a1 = fma(dot(t, x1) - s1, d, a1);                                         \
            if (CNT >= 3u) a2 = fma(dot(t, x2) - s2, d, a2);                                         \
            if (CNT >= 4u) a3 = fma(dot(t, x3) - s3, d, a3);                                         \
        }                                                                                            \
        {                                                                                            \
            vec4 t; float d;                                                                         \
            TS_BC_DECODE_ROW_BLK(BUF, nz_p1 + bo, sc_p1, sc_ro1, blk, sbit1, sign_base, w_idx, b_off, pmask, t, d) \
            b0 = fma(dot(t, x0) - s0, d, b0);                                                        \
            if (CNT >= 2u) b1 = fma(dot(t, x1) - s1, d, b1);                                         \
            if (CNT >= 3u) b2 = fma(dot(t, x2) - s2, d, b2);                                         \
            if (CNT >= 4u) b3 = fma(dot(t, x3) - s3, d, b3);                                         \
        }                                                                                            \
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
