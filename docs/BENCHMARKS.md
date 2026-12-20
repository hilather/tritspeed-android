# Benchmarks: TritSpeed vs the upstream engine on a Galaxy S26

All numbers below were measured on one phone, by us, with the conditions listed. Where a number comes from
someone else, it says so. The engine is greedy, so one run per setting gives the same text every time; speed
still moves between runs with phone temperature, screen state and what else is in memory, so treat
differences under about 10% as noise.

## Phone and conditions

- Samsung Galaxy S26 (SM-S942W): Snapdragon 8 Elite Gen 5 (SM8850), Adreno 840, 11 GB RAM, Android 17.
- Runs from `adb shell` with the command-line chat tool built from this repo (`fold8-vk-chat`), the same engine
  library as the app. Each run waits for at least 60 s since the last one, at least 7 GB free memory, thermal
  status 0 and a battery under 37 C.
- Model: Qwen4-35B-A3B. Dense body: the refusal-removed NVFP4 checkpoint the app downloads (the same for both
  columns). Routed experts: see each column.
- "Recitation": a 47-token prompt asking for two well-known texts, 256 tokens generated, thinking off.
  "Thinking high": a short factual question with thinking set to high.

## Side by side

| | Upstream engine, NVFP4 experts | TritSpeed, twinplane ternary experts |
|---|---|---|
| Experts | NVFP4 (4-bit), as shipped by upstream | Two-plane ternary, 3.15 bits per weight |
| Measured | Dec 19 2026 | Dec 20 2026 |
| Recitation, 256 tokens | 10.5 to 12.5 tok/s | 24.9 to 27.3 tok/s |
| Thinking high | 9.2 tok/s | 16.6 tok/s |
| Reading a 2,358-token prompt | not measured at this length | 23.1 tok/s (102 s) |
| Reading a 4,781-token prompt | not measured at this length | 20.6 tok/s (232 s) |
| Follow-up question on a 4,781-token document | not measured | 2.3 s to read the 26 new tokens (the document is reused) |

The upstream app's authors report 7 to 11 tok/s on a Galaxy S26 Ultra (their figure, not measured by us).

## What the columns ran

- **Upstream engine:** our fork of the upstream TensorFold engine as it stood on Dec 19 (before the TritSpeed
  engine work; exact commit not recorded), with the upstream NVFP4 experts, run from the command line, which has
  no speed cap. 256-token recitation from a cool start; about 63 expert reads from flash per two-token step.
- **TritSpeed:** this repository's engine (main at 402d71a4 plus the fixes in PR 1), twinplane experts,
  5,458 MB expert cache, refusal removal on, two-tokens-per-pass draft head on, 512-token reading chunks. The
  recitation range is two sessions on the same day; the reading numbers come from the engine's own timers
  (`TF_VK_PROFILE=1`).

## Known gaps

- The upstream column is from the day before and from our notes; the phone no longer has the upstream model
  (47 GB), so a same-day rerun needs that download.
- Reading speed for upstream was only measured on a 47-token prompt (about 8 tok/s, one token at a time), so it
  is left out of the table.
- No cool-phone reruns yet for the TritSpeed column; long thinking runs heat the phone and slow down after
  about 20 s.
