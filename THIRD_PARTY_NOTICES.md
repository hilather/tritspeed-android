# Third-Party Notices

This repository combines TritSpeed's Android app (AGPL-3.0-only, based on LocalFrontier)
with the Android Vulkan subset of the TensorFold engine (Apache-2.0) and the third-party
components listed below.

## LocalFrontier (`ThinkOffApp/tensorfold-android`)

The Android application UI, model downloader, draft head builder, voice loop, notes memory,
and Connect server are based on [ThinkOffApp/tensorfold-android](https://github.com/ThinkOffApp/tensorfold-android),
Copyright (C) 2026 ThinkOff, licensed under the GNU Affero General Public License v3.0 only
(`LICENSE`). Trademark terms for the LocalFrontier, ThinkOff, and TensorFold names and logos
are carried in `TRADEMARKS.md`.

## TensorFold Engine (`ThinkOffApp/TensorFold`, originally `ashhart/TensorFold`)

The native Vulkan inference engine under `engine/` is derived from
[ThinkOffApp/TensorFold](https://github.com/ThinkOffApp/TensorFold) (originally
[ashhart/TensorFold](https://github.com/ashhart/TensorFold)), Copyright 2026 TensorFold
contributors, licensed under the Apache License, Version 2.0 (`engine/LICENSE`).
Code originally written prior to TensorFold 0.6.0 retains its MIT notice in
`engine/LICENSES/MIT.txt`.

## PDFBox-Android (`com.tom-roush:pdfbox-android`)

On-device PDF text extraction (`app/src/main/java/com/thinkoff/tensorfold/PdfTextExtractor.java`)
depends on [TomRoush/PdfBox-Android](https://github.com/TomRoush/PdfBox-Android)
(`com.tom-roush:pdfbox-android:2.0.27.0`), a port of Apache PDFBox licensed under the
Apache License, Version 2.0 (`engine/LICENSE`).

## KaTeX (`katex@0.16.11`)

Offline LaTeX math typesetting (`app/src/main/assets/katex/`) bundles [KaTeX](https://katex.org/)
0.16.11 (`katex.min.js`, `katex.min.css`, and WOFF2 fonts), Copyright (c) 2013-2020 Khan Academy and
other contributors, licensed under the MIT License (`app/src/main/assets/katex/LICENSE`).

## Qwen Flash Next n-gram ID Helpers

`engine/zig/src/families/flashnext/ngram_geometry.zig` and related Flash Next geometry
helpers translate Hugging Face `transformers` (`models/qwen4_exp/modeling_qwen4_exp.py`)
with renamed identifiers. Copyright 2026 The Qwen Team and The HuggingFace Inc. team,
Apache License 2.0 (`engine/LICENSE`). The same helpers appear in `mlx-vlm`
(`models/qwen4_exp/language.py`), MIT License, Copyright (C) 2025 Prince Canuma.

## Connect Documentation and Example Client (`connect/`)

The API documentation and example client in `connect/` are Copyright (C) 2026 ThinkOff,
licensed under the MIT License (`connect/LICENSE`).

## Hexagon NPU Prefill Bridge

`engine/vulkan_m1/vk_hmx_bridge.c` and optional Hexagon NPU prefill kernels are adapted
from `llama.cpp` (`ggml-hexagon`) under the MIT License.

## Default Downloaded Model (Not Bundled in Repository)

No model weights are included in this repository. When the user downloads the default
checkpoint (`yanauto/Qwen4-35B-A3B-Heretic-NVFP4`) inside the app:

- **Qwen4-35B-A3B:** Copyright Qwen (`huggingface.co/Qwen/Qwen4-35B-A3B`), Apache License 2.0.
- **NVFP4 quantization:** RadixArk (`huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4`), Apache License 2.0.
- **Heretic abliteration:** yanauto (`huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4`), Apache License 2.0.
