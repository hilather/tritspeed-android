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
