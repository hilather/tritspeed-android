# Help: what this app can do

<!-- id: chat_on_phone; sections: system -->
## Chat on the phone
The model runs entirely on your phone, with no account and no internet needed. Your chats stay in the app's private storage; tap **Chats** in the bottom dock to search, pin, rename, switch, or delete chats, and tap **+** in the top bar for a fresh topic.
**Where:** The message box at the bottom of the screen, **Chats** in the bottom dock, **+** in the top bar, and **Settings → Voice** to customize the system instruction.
**Example:** "Explain how a heat pump works."
**Cost:** Uses your phone's battery and memory while answering; offline and private.

<!-- id: thinking; sections: thinking -->
## Thinking
Switch thinking on for harder questions. Tap the **Think** pill inside the message composer to cycle through Off, Low, High, and XHigh; higher levels let the model work through problems step by step before answering, while Off is quickest for simple questions.
**Where:** The **Think** pill inside the message composer, or set the default level for new chats in **Settings → Engine**.
**Example:** "Compare two mortgage plans and check which costs less after 5 years."
**Cost:** Takes more time and battery per answer; warm on long thoughts.

<!-- id: web_lookups; sections: web_lookups -->
## Web lookups
When a question needs current facts, the model searches the web, shows collapsible search and read steps, and cites pages as [1], [2] with a tappable Sources list. DuckDuckGo is used by default; Wikipedia, SearXNG or Brave can be picked in **Tools** or **Settings → Privacy**. You can also limit lookups to Wi-Fi only, optionally auto-read the top 2 search results (off by default to save reading time), or turn web lookups off anytime. After a web lookup, the model can't search your library or notes, and asks before setting alarms or sending messages, while that page is still in the chat's memory. Turn on Strict mode in **Tools** or **Settings → Privacy** to also be asked before every later search. Requires Tools to be on.
**Where:** On by default; adjust provider, Wi-Fi-only limit, Strict mode, auto-read toggle, page character limit, or turn off in **Tools** or **Settings → Privacy**.
**Example:** "What's the weather service saying for Ottawa tomorrow?"
**Cost:** Sends only your search words and opened page addresses over the internet; chat history, notes, and library files stay on the phone.

<!-- id: rendered_answers -->
## Tables, math, code, and diagrams
Replies render structured Markdown cleanly right in the chat: headings, nested lists, quotes, scrollable tables (with one-tap Copy as CSV), syntax-highlighted code blocks (with Copy code), offline mathematical formulas, and safe inline SVG diagrams (tap to zoom, toggle Show code, or Copy SVG).
**Where:** Automatic in every assistant reply.
**Example:** "Compare three battery chemistries in a table and write the energy formula."
**Cost:** Rendered offline on your phone with zero network requests.

<!-- id: attach_file; sections: context_window -->
## Attach a file
Attach text, Markdown, CSV, code or a PDF and ask about it. If a file is too long for the current window, the app offers to enlarge it and says how long reading will take.
**Where:** The paperclip button left of the message box.
**Example:** Attach `report.pdf` and ask "Summarize the main risks."
**Cost:** Reading takes roughly a minute per 2,000 words on the phone; larger files use more memory and warm the phone.

<!-- id: local_library; sections: library -->
## Local library
Point the app at one or more folders of PDFs, Markdown, or text files on your phone to build a private, offline search index. When you ask about your documents, the model searches matching passages locally and cites the exact file and page as [1], [2] — tap any citation to open the document. New or changed files are re-indexed automatically while your phone is charging, or anytime with Re-index now. To protect your files, a library search is blocked while web text is in the chat's memory, and the app asks before running a web search after reading your library.
**Where:** **Tools** in the top bar or **Settings → Privacy** (Local library).
**Example:** Add your manuals or research papers folder and ask "What did the pruning paper say about expert counts?"
**Cost:** Indexing runs locally on your phone (skipped while a reply is generating); uses a few megabytes of private storage for the search index.

<!-- id: images_screenshots; requires: vision -->
## Images and screenshots
Attach a picture or paste a screenshot from your clipboard and ask about it. The picture stays on your phone and is never uploaded.
**Where:** The paperclip button left of the message box, or paste straight into the message box.
**Example:** Paste an error screenshot and ask "What does this message mean?"
**Cost:** Adds extra memory while reading the image, freed as soon as the reply finishes.

<!-- id: share_into_app -->
## Share into the app
From another app, tap Share and choose tritspeed to send a web link, one or more PDFs/text files, or photos (when supported) straight into a chat, or select text in any app and pick "Ask tritspeed" to quote it into the message box. When a chat is already open, the app asks whether to start a new chat or add to the current one.
**Where:** Android's Share menu in your browser, Files, or Photos, and the text selection menu ("Ask tritspeed").
**Example:** Share an article from your browser to ask for a three-point summary.
**Cost:** Same reading time and memory as attaching a file or page directly.

<!-- id: context_window; sections: context_window -->
## Context window
Controls how much of the conversation and attached files the model can keep in mind at once. Bigger windows hold longer documents up to 32,768 tokens.
**Where:** Settings → Conversation length the model can see.
**Example:** Raise the window to 16,384 when reading a 20-page PDF.
**Cost:** Larger windows reserve more memory (leaving slightly less for model cache) and read long prompts more slowly.

<!-- id: remove_refusals; sections: heretic -->
## Remove refusals
Turns off the model's habit of declining harmless requests when the refusal-removal file is installed in the model folder.
**Where:** Settings → Remove refusals.
**Example:** Ask candid creative, historical, or security-research questions without boilerplate refusals.
**Cost:** Negligible time or memory impact.

<!-- id: canvas -->
## Canvas
The model can write a small self-contained web page (a chart, calculator, or simple game) and run it live right beside the chat with Preview, Code, Reload, Share, and Fullscreen controls. Pages cannot reach the internet.
**Where:** The **Canvas** button in the bottom dock.
**Example:** "Make me a tip calculator."
**Cost:** Longer replies take a bit more writing time; pages run locally in a sandbox.

<!-- id: phone_actions; sections: tools -->
## Phone actions
The model can set a timer or alarm, add a calendar event, or start a text message for you to send. Nothing counts as done unless the action actually opens on your phone for you to confirm.
**Where:** On by default; manage in **Tools** in the top bar or **Settings → Privacy**.
**Example:** "Set a 10 minute timer for the pasta."
**Cost:** Adds a small tool list (~140 tokens) to the first prompt of a chat.

<!-- id: notes; sections: tools -->
## Notes
Ask the app to remember something and it saves the note privately on your phone. Relevant notes are brought back automatically when you ask a related question later.
**Where:** Works automatically when Tools are on; view saved notes from **Tools** in the top bar.
**Example:** "Remember my bike lock code is 4821."
**Cost:** Stored privately on your phone; almost zero memory or battery cost.

<!-- id: voice; sections: voice -->
## Voice
Voice is split into two controls: tap the **Mic** button inside the message composer to dictate into the box without auto-sending (so you can edit or attach a file first), or tap **Voice** in the bottom dock for Hands-free mode — a continuous offline listen-answer-speak loop that keeps going across web lookups and pauses automatically after 2 minutes of silence. You can also tap the speaker icon on any answer to read it aloud anytime — Markdown formatting, links, and code blocks are cleaned automatically so answers sound natural. Runs entirely on the phone (requires Android 12 or newer for offline speech recognition and an offline voice installed in your phone's text-to-speech settings).
**Where:** The **Mic** button inside the composer (dictate), **Voice** in the bottom dock (Hands-free), the speaker icon on every answer, and **Settings → Voice** (short spoken answers, speaking speed, offline voice picker, test voice, and pause before sending).
**Example:** While cooking, turn on Hands-free and ask "How long do I boil an egg for a soft yolk?"
**Cost:** Speech output is light; keeping the mic open in Hands-free mode keeps the screen awake and uses extra battery.

<!-- id: speed_heat; sections: performance_heat -->
## Speed, heat, and Cool mode
A pace setting keeps long answers from overheating the phone: Auto slows down as the phone warms, Fixed holds a set speed, and generation pauses if the phone gets too hot. For one-tap thermal control, tap the **Cool** pill in the bottom dock to cap writing speed to 10 tokens/sec with a live heat readout (and paced document reading when supported by your engine). **Faster replies** keeps one CPU core busy while the model answers so the phone does not slow its clock between steps: about 20% faster replies, but the phone runs warmer and uses more battery while answering (off by default). It has no effect while Cool mode is on, and it pauses whenever the phone slows replies to cool down. Speed details also show live tokens per second, guess-ahead rate, memory hits, prompt speed, temperature, and a saved one-line summary under each reply.
**Where:** The **Cool** pill in the bottom dock, and **Settings → Engine**.
**Example:** Switch Cool on before reading a long document on battery, or turn on Show speed details to watch live speed and temperature.
**Cost:** Cool mode and speed caps trade a little reply speed for a cooler phone, longer battery life, and steadier long-session performance.

<!-- id: cool_mode; requires: read_pace -->
## Cool mode (paced document reading)
Your engine build supports paced prompt reading in Cool mode: in addition to capping writing speed at 10 tokens/sec, Cool mode adds short breathing room between long-document reading chunks so big PDFs stay comfortable in the hand.
**Where:** The **Cool** pill in the bottom dock.
**Example:** Switch Cool on before asking about a 4,000-token PDF on battery.
**Cost:** Reading long prompts takes a little longer, saving battery and preventing thermal throttling.

<!-- id: free_memory -->
## Free memory
Opens your phone's own memory cleaner so other apps release memory before you read a long document.
**Where:** The **Free RAM** button on the start screen and in Model Manager.
**Example:** Tap Free RAM when the start screen shows less free RAM than full speed wants.
**Cost:** None — just helps the model keep more of its cache in memory.

<!-- id: fast_mode_draft; sections: performance_heat -->
## Fast mode, guess-ahead, prompt reading, and memory
Tune speed and memory in Settings: switch between full precision and 2-bit fast mode (with an optional faster-loading 2-bit pack), enable the built-in guess-ahead helper (two tokens per step with identical answers), choose Auto/GPU/NPU prompt reading, adjust the model memory slider, keep hot parts pinned in memory, or use 6-expert speed mode.
**Where:** **Settings → Engine**.
**Example:** Enable the guess-ahead helper for faster replies with no quality change.
**Cost:** Building the guess-ahead helper uses 0.45 GB of storage once; building the faster-loading 2-bit pack creates an extra 10.4 GB file (needs 12 GB free); 2-bit or 6-expert modes trade a small amount of accuracy for speed.

<!-- id: stop_repeats; sections: dry -->
## Stop repeats
An optional setting that gently discourages the model from looping on the same phrase during very long answers.
**Where:** **Settings → Engine** (Stop repeating phrases).
**Example:** Turn on if you write long stories or detailed outlines.
**Cost:** Tiny CPU overhead per token; off by default.

<!-- id: connect_server; sections: connect_server -->
## Connected apps and Server mode
Other apps on your phone can ask your permission to use the model locally. Server mode lets computers on your own Wi-Fi use it too, protected by a key. It never answers the internet.
**Where:** **Tools** in the top bar or **Settings → Server**.
**Example:** Turn on Server mode while on the charger to query your phone's model from your laptop.
**Cost:** Runs a background service with a notification while Server mode is on; best used on the charger.

<!-- id: model_manager; sections: models -->
## Models and switching
Download, import, or switch between models installed on your phone. You can keep the full-quality twinplane model, the smaller one-plane phone build (when supported by your engine), or both, and switch anytime without losing your chat text.
**Where:** **Settings → Server** (Models), or tap the model pill in the chat header.
**Example:** Download from your local Wi-Fi server or import a local folder, then tap the model pill at the top of the chat to switch.
**Cost:** Switching unloads the old model and keeps each model's saved readings separate; your conversation text stays and any chat without a saved reading for the new model is re-read only when you message it.

<!-- id: one_plane_model; requires: one_plane_pack -->
## One-plane phone build
Your engine build supports the compact one-plane phone model (~5.2 GB), which keeps all experts resident in memory for faster replies and uses less storage than the ~13 GB twinplane model.
**Where:** Model Manager (tap the model pill in the chat header or **Settings → Server**).
**Example:** Switch to the one-plane build for quick everyday chats and back to twinplane for long, detailed answers.
**Cost:** Needs about 7 GB free to install; either model alone is a complete install.

<!-- id: model_files_download; sections: model_files, custom_model_url -->
## Model files and local downloads
Verify that your downloaded model files are intact anytime, or point the downloader at a server on your own Wi-Fi instead of Hugging Face. Every file is verified against its cryptographic checksum before use.
**Where:** Model Manager (Model Source) and **Settings → Server** (Model files).
**Example:** Host the model folder on your laptop over home Wi-Fi for a faster transfer to your phone.
**Cost:** Full file verification reads all model weights and takes several minutes; best done on the charger.

<!-- id: about_diagnostics; sections: about -->
## About, licences, and diagnostics
Check the app version, loaded model details, and open-source licences (including the AGPL-3.0 source link), or copy a compact diagnostics summary to share when reporting a bug.
**Where:** **Settings → Server** (About & diagnostics).
**Example:** Tap Copy diagnostics before filing a bug report so device and engine details are included without your chat history.
**Cost:** None — diagnostics never include your conversations or notes.

<!-- id: remembered_docs; requires: state_save -->
## Remembered documents
Once the model has read a long file or conversation, it saves its reading state to storage. Reopen that chat days later and ask follow-up questions in seconds without waiting for it to read the whole document again.
**Where:** Automatic for long chats; see storage used or clear saved readings in **Tools** or **Settings → Privacy**.
**Example:** Read a 4,000-token PDF today, close the app, and ask a follow-up tomorrow in under 5 seconds.
**Cost:** Uses roughly 250 MB for a 5,000-token document (~500 MB at 16K), capped in Settings (2 GB default, evicted oldest-first).

<!-- id: advanced_settings; sections: advanced -->
## Advanced settings
Experimental engine switches grouped into Prompt reading, Answering speed, Memory, Model and quality, Heat and pacing, Diagnostics, and Developer tuning. Every row states whether it keeps identical output bits (Exact), changes answers, or only writes diagnostic logs.
**Where:** **Settings → Advanced** (fifth tab after Server), with Copy advanced settings, Reset all to defaults, Extra engine flags, and Share last engine log.
**Example:** Enable Logits SHA-256 hash in Diagnostics to confirm two runs match bit for bit, or test Batched reading for the ternary body without restarting the app.
**Cost:** Exact switches change only speed or memory; answer-changing switches can alter reply quality and prevent reusing older saved readings.

<!-- adv: adv_prefill_chunk -->
- **Chunked prompt reading**: Reads prompt tokens in chunks per layer pass so each routed expert is read once per chunk. Exact. Default: 512 with a pack (app-forced). Measured: Shipping.

<!-- adv: adv_prefill_moe_mb -->
- **Grouped expert reading**: Groups routed expert work by expert ID across each prefill chunk. Exact. Default: On (1) with a pack. Measured: Shipping.

<!-- adv: adv_prefill_mb -->
- **Batched reading, all stages**: Turns on multi-token batched prefill across reading stages (forcing this turns off the GPU body batch default). Exact. Default: On (1) with a pack. Measured: Shipping (turns off GPU body batch default).

<!-- adv: adv_gpu_prefill_batch -->
- **Batched reading for the ternary body**: Enables chunk-wide GPU prefill batching across hyper-connections, dense body, attention, and DeltaNet. Exact (0-bit host test). Default: Engine default (off while all-stages batching is forced). Measured: Phone A/B owed.

<!-- adv: adv_prefill_qsa_mb -->
- **Batched attention stage (QSA)**: Independently toggles batched attention prep and KV-reuse reading. Exact. Default: Follows batched reading. Measured: Shipping stage switch.

<!-- adv: adv_prefill_hc_mb -->
- **Batched hyper-connections stage (HC)**: Independently toggles batched hyper-connection and router prefill kernels. Exact. Default: Follows batched reading. Measured: Shipping stage switch.

<!-- adv: adv_prefill_gdn_mb -->
- **Batched DeltaNet stage (GDN)**: Independently toggles batched DeltaNet conv1d and recurrence reading. Exact. Default: Follows batched reading. Measured: Shipping stage switch.

<!-- adv: adv_gdn_chunk -->
- **Chunked DeltaNet in reading**: Sets the block size (0, 16, or 32) for chunkwise parallel WY DeltaNet recurrence during reading. Exact. Default: 16 with a pack. Measured: Phone hashes identical (Dec 22).

<!-- adv: adv_batch_fallback -->
- **Per-stage batch fallbacks**: Comma-separated list of prefill stages to fall back to 2-token mode for surgical bisection on device. Exact. Default: None. Measured: Bisect tool.

<!-- adv: adv_coop_body -->
- **Cooperative body kernels**: Uses decode-once cooperative-matrix INT8 matrix multiply for dense body projections on long chunks. Changes answers (INT8 activation quantization). Default: Off. Measured: Needs KL and trivia checks.

<!-- adv: adv_coop_body_min_tok -->
- **Cooperative body min tokens**: Minimum chunk token count (64–1024) required before engaging cooperative INT8 body kernels. Changes answers. Default: 256. Measured: Not measured on the phone yet.

<!-- adv: adv_coop_body_split -->
- **Cooperative body split 2048x4096**: Splits 512-token chunks into two 256-token cooperative passes on wide output projections. Changes answers. Default: On (1). Measured: Not measured on the phone yet.

<!-- adv: adv_qsa_coop_attn -->
- **Cooperative attention in reading**: Uses FP16 cooperative-matrix FlashAttention for long prompt reading. Changes answers (FP16). Default: Off (on when cooperative body is on). Measured: Fixes slowdown on long reads (~7.5k tokens); needs KL and trivia checks.

<!-- adv: adv_qsa_chunk_attn -->
- **Chunked attention in reading**: Uses the 4-head by 4-token shared-memory attention kernel for 16x KV reuse. Exact (0-bit host test). Default: Engine default (on with GPU batch). Measured: 0 bit diffs vs standard batched attention on host test.

<!-- adv: adv_qsa_chunk_min_ctx -->
- **Chunked attention min context**: Context length threshold where attention switches to the chunked shared-memory kernel. Exact. Default: 2049 (0 when forced on). Measured: Exact (0-bit host test).

<!-- adv: adv_prefill_moe_idot -->
- **INT8 expert reading**: Uses batched INT8 dot-product kernels for ternary expert prompt reading. Changes answers. Default: Off. Measured: Parked.

<!-- adv: adv_int8_grain -->
- **INT8 activation grain**: Sets activation quantization granularity (per token, per 128, or per 32) when INT8 expert reading is active. Changes answers. Default: per 128. Measured: Parked.

<!-- adv: adv_gdn_recur_mode -->
- **DeltaNet recurrence kernel**: Selects the DeltaNet recurrence kernel variant (auto, mb, m2_dyn, or m2_copy). Exact. Default: auto. Measured: Exact (host and self-test verified).

<!-- adv: adv_hmx_prefill -->
- **NPU prompt reading**: Runs prompt reading on the Hexagon NPU instead of GPU (disabled when the ternary dense body is active). Changes answers (own NPU numerical rounding). Default: Off (Auto; follows Engine tab). Measured: 74–76 tok/s path stays opt-in.

<!-- adv: adv_pf_auto -->
- **Skip prefetch router when idle**: Skips speculative prefetch routing while flash storage is idle (0 = off, 1 = default 2-step, 2–16 = step window). Exact. Default: 1 with a pack. Measured: Shipping.

<!-- adv: adv_pf_max -->
- **Prefetch depth**: Maximum experts prefetched ahead per layer during reply generation (0–8). Exact. Default: 2. Measured: Not measured on the phone yet.

<!-- adv: adv_pf_guard -->
- **Prefetch anti-thrash guard**: Prevents speculative prefetching from evicting recently used experts. Exact. Default: On (1). Measured: Not measured on the phone yet.

<!-- adv: adv_async_pf -->
- **Async background prefetch**: Runs speculative expert reads asynchronously off the decode critical path. Exact. Default: On (1). Measured: Not measured on the phone yet.

<!-- adv: adv_pf_shared_only -->
- **Prefetch shared weights only**: Restricts speculative prefetching to shared-only patterns. Exact. Default: Off (0). Measured: Not measured on the phone yet.

<!-- adv: adv_chain_layers -->
- **Chained layers per submit**: Maximum consecutive MoE layers chained into one GPU command buffer submit (0–6). Exact. Default: 4. Measured: Census owed (Heretic and adapter layers break chains).

<!-- adv: adv_hit_overlap -->
- **Overlap hits with misses**: Runs GPU compute for cache-hit experts while flash threads load missed experts. Exact. Default: On (1). Measured: Not measured on the phone yet.

<!-- adv: adv_spec_m -->
- **Drafts per step**: Number of draft tokens verified per speculative decode step (2, 3, or 4). Exact. Default: 2. Measured: Not measured on the phone yet.

<!-- adv: adv_ngram_draft -->
- **N-gram draft helper**: Fills extra speculative draft slots from recent prompt and reply n-gram matches. Exact. Default: Off (0). Measured: Not measured on the phone yet.

<!-- adv: adv_spec_gate2 -->
- **Draft step-2 confidence gate**: Minimum draft confidence required before speculating a second draft token (0.0–1.0). Exact. Default: 0.0. Measured: Not measured on the phone yet.

<!-- adv: adv_spec_gate3 -->
- **Draft step-3 confidence gate**: Minimum draft confidence required before speculating a third draft token (0.0–1.0). Exact. Default: 0.0. Measured: Not measured on the phone yet.

<!-- adv: adv_cache_safe_clamp -->
- **Safe cache clamp**: Clamps the expert cache against live free memory to prevent low-memory kills. Exact. Default: On (1, app). Measured: Shipping.

<!-- adv: adv_cache_reserve_mb -->
- **Cache reserve (MB)**: Extra memory in megabytes reserved outside the expert cache for KV window and vision buffers. Exact. Default: From window and vision needs. Measured: Not measured on the phone yet.

<!-- adv: adv_evict -->
- **Eviction policy**: Chooses least-frequently-used (lfu) or least-recently-used (lru) replacement when the expert cache is full. Exact. Default: lfu. Measured: Not measured on the phone yet.

<!-- adv: adv_io_mode -->
- **Flash read mode**: Chooses O_DIRECT (avoids page-cache thrash) or buffered pread for expert reads from flash storage. Exact. Default: odirect. Measured: Not measured on the phone yet.

<!-- adv: adv_io_threads -->
- **Flash read threads**: Number of worker threads reading missed experts from flash storage (1–16). Exact. Default: 8. Measured: Not measured on the phone yet.

<!-- adv: adv_io_chunks -->
- **Flash read chunks**: Parallel read chunks per expert transfer (1–8). Exact. Default: 2. Measured: Not measured on the phone yet.

<!-- adv: adv_q4 -->
- **4-bit dense body**: Uses 4-bit quantized dense body weights (off falls back to 8-bit dense weights). Changes answers. Default: On (1). Measured: P953 ternary body stays (Dec 24).

<!-- adv: adv_q4_lm -->
- **4-bit output head**: Uses 4-bit quantized output head weights (off uses 8-bit output head weights). Changes answers. Default: On (1, follows 4-bit body). Measured: P953 ternary body stays (Dec 24).

<!-- adv: adv_ternary_body -->
- **Ternary body**: Loads the P953 ternary dense body pack (body_ts.bin) from the model folder after checking its TFVTSBD1 v2 header and exact file size. Changes answers. Default: On when present for Twinplane and Sinkguard (or when declared by a manifest bodyFile); off for One-Plane. Measured: Champion setup.

<!-- adv: adv_lora -->
- **Attention adapter**: Loads the runtime HF PEFT attention LoRA adapter from the model folder after checking tensor names, layer types, shapes, and scale metadata. Changes answers. Default: On when present (Twinplane declares lora_tw_r1.safetensors; Sinkguard declares lora_sg.safetensors; manifests may override loraFile). Measured: Champion setup.

<!-- adv: adv_lora_bf16 -->
- **Attention adapter BF16 weights**: Stores runtime attention adapter weights in BF16 instead of FP32. Changes answers. Default: Off (FP32). Measured: Not measured on the phone yet.

<!-- adv: adv_router_override -->
- **Router replacement**: Loads a retrained router override file from the model folder after checking its safetensors header and layer shapes. Changes answers. Default: On when present for Sinkguard (router_sg.safetensors) or when declared by a manifest routerFile; models without a routerFile only load legacy router_override.safetensors if placed in the folder (never another model's router). Measured: Sinkguard recipe; trained routers cost about 10–14 trivia answers on twinplane.

<!-- adv: adv_heretic_experts_only -->
- **Heretic experts-only**: Zeros the attention half of the refusal-removal edit so dense weights are not edited twice. Changes answers. Default: On (1) with a pack. Measured: Shipping.

<!-- adv: adv_heretic_scale -->
- **Heretic strength**: Multiplier controlling the strength of the refusal-removal edit (0.0–2.0). Changes answers. Default: 1.0. Measured: Not measured on the phone yet.

<!-- adv: adv_topk -->
- **Active experts per token**: Overrides how many routed experts run per token (1–16). Changes answers. Default: Via Top-6 setting (8 default). Measured: Via Top-6 setting.

<!-- adv: adv_topk_norm_k -->
- **Expert weight normaliser**: Denominator top-K count for router softmax normalization (0 renormalizes to active K). Changes answers. Default: Via Top-6 setting (0 or 8). Measured: Via Top-6 setting.

<!-- adv: adv_dry_last_n -->
- **DRY repeat window**: Lookback window in tokens for repeat control when DRY is enabled (64–8192). Changes answers. Default: 1024. Measured: Best Dell row used 4096 with allowed length 2 (capture only).

<!-- adv: adv_dry_base -->
- **DRY exponential base**: Exponential growth base for repeat control penalties when DRY is enabled (1.0–4.0). Changes answers. Default: 1.75. Measured: Best Dell row used 1.75 (capture only).

<!-- adv: adv_pace_tps -->
- **Fixed decode pace override**: Directly sets the engine decode speed cap in tokens/sec (0 = uncapped). Exact. Default: Off (follows Thermal speed limit). Measured: Pacing sweep owed.

<!-- adv: adv_cache_audit -->
- **Cache audit log**: Prints expert cache hit, miss, overlap, and eviction summary lines after each turn. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_gpu_prof -->
- **GPU kernel profiler**: Collects per-kernel Vulkan timestamp profiles during reading and writing. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_step_timing -->
- **Per-step timing log**: Prints per-token step timing breakdowns to the engine log. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_profile -->
- **Full engine profiler**: Prints detailed stage timings for prefill, embedding loads, and decode. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_logits_sha -->
- **Logits SHA-256 hash**: Prints SHA-256 hashes of prompt-end and reply logits to verify bit-exact runs. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_print_ids -->
- **Print token IDs**: Prints encoded prompt and generated token IDs to the engine log. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_ts_check -->
- **Ternary expert check**: Verifies N ternary expert and adapter GPU outputs against CPU reference at engine open. Diagnostic. Default: Off (0). Measured: Diagnostic only.

<!-- adv: adv_ts_body_check -->
- **Ternary body check**: Verifies N ternary body GPU projections against CPU reference at engine open. Diagnostic. Default: Off (0). Measured: Diagnostic only.

<!-- adv: adv_batch_selftest -->
- **Batch kernel self-test**: Runs batched-versus-2-token GPU kernel self-tests at engine open. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_gdn_selftest -->
- **DeltaNet kernel self-test**: Runs DeltaNet recurrence GPU kernel self-tests at engine open. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_chain_probe -->
- **Chain layer probe**: Logs why each layer continued or broke command-buffer chaining. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_route_trace -->
- **Router trace dump**: Writes per-layer router logits to a trace file in the app files folder. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_disable_prefix_reuse -->
- **Disable KV prefix reuse**: Forces full prompt re-reading on every turn instead of reusing the live KV prefix. Diagnostic. Default: Off. Measured: Diagnostic only.

<!-- adv: adv_a23_pipe -->
- **Pipeline A2/A3 stripes**: Overlaps NPU A2 and GPU A3 in 128-token stripes during NPU prompt reading. Exact. Default: On (1). Measured: Exact (bit-identical).

<!-- adv: adv_a45_pipe -->
- **Pipeline A4/A5 stripes**: Overlaps NPU A4 and GPU A5 in 128-token stripes during NPU prompt reading. Exact. Default: On (1). Measured: Exact (bit-identical).

<!-- adv: adv_overlap_batches -->
- **Prefill overlap batches**: Number of sub-batches overlapped during chunked MoE prompt reading (2–16). Exact. Default: 4. Measured: Exact.

<!-- adv: adv_ck_submit_units -->
- **Chunk submit units**: Token-pair units per GPU submit during chunked prefill MoE execution (1–512). Exact. Default: 64. Measured: Exact.

<!-- adv: adv_ple_odirect -->
- **PLE O_DIRECT reads**: Uses O_DIRECT when reading per-layer embedding rows during chunked prompt reading. Exact. Default: On (1). Measured: Exact.

<!-- adv: adv_ple_threads -->
- **PLE reader threads**: Parallel threads loading per-layer embedding rows during chunked prompt reading (1–32). Exact. Default: 16. Measured: Exact.

<!-- adv: adv_spin_us -->
- **Fence busy-spin**: Microseconds to busy-spin before blocking on Vulkan fences (0 uses kernel wait). Exact. Default: 0 (kernel wait). Measured: 0 measured 3.3 ms/step faster on Adreno 840.

<!-- adv: adv_pipe_threads -->
- **Pipeline compile threads**: Parallel threads compiling Vulkan compute pipelines at cold start (1–8). Exact. Default: Auto. Measured: Exact.

<!-- adv: adv_auto_flush -->
- **Auto-flush dispatch limit**: Submits and waits after this many GPU dispatches to avoid Adreno watchdog timeouts (0 = off). Exact. Default: 1024. Measured: Exact.
