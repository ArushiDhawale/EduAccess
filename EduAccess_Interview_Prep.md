# EduAccess — Interview Deep-Dive Sheet

> **How to use this sheet:** Read §1 and §11 right before the interview. The **bold numbers** in §9 are the ones to memorize cold. Section §12 lists things you must *not* overclaim — an AI/ML interviewer will test whether you know the difference between "wired up" and "works well."

---

## 1. The 60-second pitch (memorize this)

> "EduAccess is an inclusive classroom assistant I built in Streamlit. It attacks the accessibility gap in lectures from both ends: it turns lecture audio/video into text with a locally running Whisper model, then uses Gemini to turn that text into structured notes, simpler language, and regional-language translations. On the sign-language side it has a two-way Indian Sign Language pipeline — MediaPipe hand landmarks plus a small trained classifier for sign-to-text, and a vocabulary-driven text-to-gloss mapping for the reverse direction. The whole thing is a single app with seven sidebar views, deployable on Streamlit Community Cloud with a secrets-managed API key."

**One-line positioning:** *lecture → transcript → accessible, personalized learning material, with ISL as a second communication channel.*

**Honest framing:** It is a working prototype/integration project, not a production ASR or ISL system. Your strength is **systems integration across speech, vision, and LLMs** — lead with that, and be candid about the gaps in §12.

---

## 2. Problem, users, and scope

| Accessibility gap | EduAccess response |
|---|---|
| Students miss content in live lectures | Live captions / recorded-audio transcription |
| Re-reading a long transcript is cognitively heavy | Structured AI summary + revision questions |
| Complex jargon blocks understanding | "Simplify Content" rewrite |
| English-only material excludes regional-language learners | Translation into 10 Indian languages |
| Deaf/hard-of-hearing students need sign support | Two-way ISL translator + letter-spelling view |

**Target users:** students with hearing/visual or language barriers, non-native English speakers, and any learner who wants faster lecture revision.

**What it deliberately does not do:** user accounts, persistence/database, real-time streaming inference, model training inside the app, or clinical-grade sign recognition.

---

## 3. Architecture at a glance

```mermaid
flowchart TD
    U[Student / Teacher] --> S[Streamlit UI · app.py]

    S --> A[Audio/Video Transcription]
    A -->|moviepy + ffmpeg| W[WAV audio]
    W --> F[faster-whisper · base.en · CPU · int8]
    F --> T[Plain-text transcript + WebVTT cues]

    S --> L[LLM Features]
    L --> G[Google Gemini · google-genai client]
    G --> N[Structured notes / Simplified text / Translation]

    S --> I[ISL Features · isl_feature.py]
    I --> C[Camera frame → OpenCV decode]
    C --> M[MediaPipe HandLandmarker → 21 landmarks]
    M --> NM[Normalize landmarks]
    NM --> P[Trained classifier .pkl → sign label]
    I --> V[Text/Speech → vocabulary → ISL gloss → sign video]

    S --> LIVE[Live captions]
    LIVE -->|committed version| B[Browser Web Speech API · templates/index.html]
    LIVE -->|current local version| F
```

**Three independent ML/AI subsystems:**
1. **Speech:** ASR (Whisper via CTranslate2) — local inference.
2. **Language:** LLM prompting (Gemini) — remote API inference.
3. **Vision:** hand-landmark detection + classical ML classifier — local inference.

That separation is a good answer to "what was the hardest engineering part?" — *three very different inference stacks, different latency/privacy/cost profiles, unified behind one UI.*

---

## 4. Repository map (exact files)

| Path | Role |
|---|---|
| `app.py` | Main Streamlit app, 7 sidebar pages, all UI + Whisper/VTT/translation logic |
| `utils/summarizer.py` | Gemini helpers: `generate_lecture_summary()`, `simplify_content()` |
| `isl_feature.py` | Glue layer that loads and renders the bundled ISL services |
| `templates/index.html` | Browser Web Speech API live-caption widget (committed live-caption path) |
| `isl/` | Intended folder for `A.png` … `Z.png` finger-spelling images |
| `EduAccess - Copy - Copy/` | Bundled ISL subsystem: dataset, training/eval scripts, model, vocabulary, services, tests, assets |
| `requirements.txt` | streamlit, faster-whisper, moviepy, google-genai, numpy, opencv-headless, mediapipe, SpeechRecognition, gTTS, scikit-learn, joblib, Pillow |
| `packages.txt` | `ffmpeg` (system dependency on Streamlit Cloud) |
| `.streamlit/config.toml` | `[server] headless = true` |
| `README.md` | Setup, deployment, and feature documentation |
| `.gitignore` | Excludes `.streamlit/secrets.toml`, `.env`, keys, `__pycache__` |

---

## 5. Feature deep dive — Speech

### 5.1 Recorded audio/video transcription (`app.py` lines ~251–317)

**Exact pipeline:**
1. `st.file_uploader` accepts `mp4, mov, mkv, mp3, wav, m4a`.
2. Extension decides `is_video`; file is written to `tempfile.NamedTemporaryFile(delete=False, ...)`.
3. For video: `VideoFileClip(media_path).audio.write_audiofile(audio_path, logger=None)` → WAV; clip is closed to free resources.
4. `load_whisper_model()` → `WhisperModel("base.en", device="cpu", compute_type="int8")`, decorated with `@st.cache_resource` so the model is created **once per app process and shared across reruns/sessions**, not once per upload.
5. `model.transcribe(audio_path, beam_size=1)` returns `(segments_generator, info)`; code materializes with `list(...)`.
6. `plain_text = " ".join(s.text.strip() for s in segments)`.
7. For video only: `generate_vtt(segments)` writes a WebVTT file → `st.video(..., subtitles=vtt_path)` + download button.
8. Both paths offer a `.txt` download; audio path also shows the audio player and text area.

**WebVTT details:** starts with `WEBVTT\n\n`, then numbered cues `1`, `start --> end`, `text`, blank line. Timestamps are `HH:MM:SS.mmm` via `format_timestamp()` (hours = `seconds // 3600`, minutes = `(seconds % 3600) // 60`, seconds = `seconds % 60`, formatted `{secs:06.3f}`).

**Whisper internals you should be able to explain:**
- Audio is resampled to **16 kHz mono**, converted to a **log-mel spectrogram** in 30-second windows.
- A **Transformer encoder** produces audio representations; an **autoregressive Transformer decoder** generates text tokens conditioned on the audio and previously generated tokens.
- Special tokens control **task** (transcribe vs translate), **language**, timestamp behavior, and no-speech detection. Segment timestamps come from the model's timestamp tokens/alignment.
- `base.en` is the **English-only** base checkpoint (~74M parameters): small enough for CPU, but weaker than `small`/`medium` on accents, noise, and overlapping speech. English-only removes the language-detection branch and slightly reduces compute.
- **faster-whisper** reimplements Whisper inference in **CTranslate2** (C++): quantized weights, fused attention kernels, SIMD-optimized CPU path. Same weights, typically 2–4× faster and much lower memory than the reference PyTorch implementation.
- `compute_type="int8"` quantizes FP32/FP16 weights to 8-bit integers → roughly halves memory and speeds up CPU matmuls, at a small accuracy cost. Quantization error `‖W − Q(W)‖²` can compound through layers, especially for rare or phonetically similar words.
- `beam_size=1` = **greedy decoding** (`y_t = argmax_y P(y | y<t, x)`). Fastest, but no beam search means no globally optimal sequence — WER degrades vs. `beam_size=5`. Deliberate speed/latency tradeoff for a CPU-only free-tier deployment.

**Compatibility shim (lines 7–25):** faster-whisper passes `metadata_errors` to `av.open()`; some PyAV versions reject that kwarg. The code monkey-patches `av.open` with `_safe_av_open`, retries without the kwarg on the specific `TypeError`, and re-raises everything else. Good talking point about dependency-hell debugging in production deployments.

### 5.2 Live captions — two versions exist (know both!)

**Committed version (`git HEAD`):** the Live Lecture tab reads `templates/index.html`, HTML-escapes it into an `iframe srcdoc` with `allow="microphone *; clipboard-write *"`, and offers an "open in new tab" base64 data URL fallback. The HTML uses the **Web Speech API**:
- `SpeechRecognition || webkitSpeechRecognition`, `continuous = true`, `interimResults = true`, `maxAlternatives = 1`, `lang = "en-IN"` (changed from `en-US` in the current working tree).
- Pre-requests mic access with `getUserMedia({audio:true})` then stops tracks.
- `onresult` appends final transcripts and shows interim results separately; `onerror` handles `not-allowed`, `audio-capture`, `network`, `no-speech`, `aborted`; `onend` auto-restarts after **400 ms** while recording.
- Download uses a `Blob` + object URL; browser support effectively Chrome/Edge desktop, HTTPS required.

**Current working-tree version (uncommitted):** that iframe was replaced by `st.audio_input("Record lecture audio")`, written to a temp WAV and transcribed with the same cached Whisper model — i.e., **record-then-transcribe, not true real-time**. The `templates/index.html` file still contains the Web Speech widget but is no longer rendered by `app.py`.

**Comparison to discuss:**

| | Web Speech API (committed) | Whisper on `audio_input` (local) |
|---|---|---|
| Latency | True live/interim captions | After recording ends |
| Where audio goes | Browser vendor's speech service | Stays local (better privacy) |
| Accuracy | Variable by browser/accent | More consistent, English-only model here |
| Reliability | Browser/HTTPS/mic dependent | Deterministic, CPU-bound |

**Never say** "our live captions run Whisper in real time" — they don't.

### 5.3 The bundled ISL ML subsystem — the real ML core

This lives in `EduAccess - Copy - Copy/` and is reused by `isl_feature.py`. It is a complete, self-contained ML project: data → preprocessing → training → evaluation → serving.

```
Camera frame / sign video / webcam
  → OpenCV (BGR→RGB)
  → MediaPipe HandLandmarker (hand_landmarker.task, IMAGE mode, 1 hand)
  → 21 landmarks × (x, y, z) = 63 raw values
  → wrist-centred + scale-normalized 63-D vector
  → RandomForestClassifier (joblib .pkl) → class index → label via label_mapping.json
  → confidence gate + rolling-window majority vote → stable sign → sentence + TTS
```

#### (a) Feature extraction — `services/hand_landmarks.py`
- `HandLandmarkExtractor(max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)` loads `assets/hand_landmarker.task` (7.5 MB) via `mp.tasks.vision.HandLandmarker`, `RunningMode.IMAGE`. In the app wrapper it is constructed with **0.6 / 0.6** confidences.
- `extract_landmarks(frame)` returns `(landmarks, annotated_frame)`; it converts BGR→RGB, wraps as `mp.Image(SRGB, rgb)`, uses **only the first detected hand**, builds a `21×3` NumPy array from `lm.x, lm.y, lm.z`, and draws green keypoints on the frame for visualization.
- **Normalization — `normalize_landmarks(landmarks)` (the key interview detail):**
  1. Validate shape `(21, 3)`, else `ValueError`.
  2. `wrist = coords[0]`; `shifted = coords - wrist` → translation invariance (wrist becomes origin `[0,0,0]`).
  3. `scale_dist = ‖shifted[9]‖` — distance from wrist to **landmark 9 (middle finger MCP)** → scale invariance (hand distance from camera no longer matters).
  4. Guard `scale_dist < 1e-6 → 1.0`; return `(shifted / scale_dist).flatten()` → **63-D feature vector**, with wrist at origin and wrist→middle-MCP distance equal to 1.0.
- The identical normalization is used in training-data collection, video extraction, mock-data generation, and inference — that consistency is a genuine engineering strength to highlight.

#### (b) Classifier — `services/sign_predictor.py`
- `ISLSignPredictor(model_path, label_mapping_path)` loads the pickle with `joblib.load` and builds `reverse_mapping = {int(k): v}`.
- `predict(features)` reshapes to `(1, 63)`; if the estimator has `predict_proba`, it returns `{"label", "confidence"}` using `argmax` probability; otherwise falls back to `predict` with confidence `1.0`. Exceptions are caught → `None`.
- `is_model_loaded()` requires **both** model and non-empty mapping.
- **Model:** scikit-learn **`RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, class_weight='balanced')`**, persisted as `models/isl_static_classifier.pkl` (~896 KB). `class_weight='balanced'` counters imbalance in the 7 class counts (31–68 samples).
- **Why RandomForest for static gestures?** works well on small tabular data, needs little preprocessing, gives probability estimates, and is robust to feature noise; no GPU required. Tradeoff: it ignores temporal dynamics — it classifies *one frame*, not a gesture sequence.

#### (c) Temporal smoothing — `PredictionSmoother`
- `PredictionSmoother(smoothing_window=8, min_stable_frames=4, confidence_threshold=0.70)`; the standalone app exposes sliders defaulting to **0.75 / 8 / 4**.
- `add_prediction(pred)` → appends to a `deque(maxlen=window)`; predictions below the confidence threshold are stored as `None`; returns a label only when the **majority count in the window ≥ min_stable_frames** (`Counter.most_common(1)`). This is a rolling majority vote with a confidence gate, not consecutive-frame voting — it suppresses flicker while tolerating brief dropouts.

#### (d) Training/evaluation pipeline — `ml/`
| Script | What it does |
|---|---|
| `preprocess.py` | Loads CSV, validates 64 columns (`label` + 63 features), drops NaN/malformed rows, validates labels against vocabulary, returns `(X, y, report)`. |
| `train.py` | `LabelEncoder` → writes `label_mapping.json`; `train_test_split(test_size=0.2, random_state=42, stratify=...)` (stratified only when every class has ≥2 samples); trains the RandomForest above; prints accuracy + `classification_report`; `joblib.dump`s the model. |
| `evaluate.py` | Reloads model + mapping, filters to known labels, computes accuracy, weighted precision/recall/F1, confusion matrix, classification report. |
| `collect_data.py` | Webcam capture CLI (`--label`, `--num_samples`, `--delay`): flip frame, detect landmarks, normalize, append rows. |
| `train_from_videos.py` | Extracts landmarks from labelled `.mp4/.mov/.avi` in `assets/signs/`, sampling every 3rd frame; filename → label. |
| `generate_mock_data.py` | Deterministic synthetic landmark generator: per-sign trig pose signature + Gaussian noise (σ=0.04), re-normalized; seeds derived from the gloss characters. |

**Dataset on disk:** `data/isl_dataset.csv` — **335 rows × 64 columns**, 7 classes: `GOOD_MORNING 68, SORRY 66, NO 46, PLEASE 43, HELLO 42, YES 39, THANK_YOU 31`. Wrist features are exactly `(0,0,0)` and wrist→landmark-9 distance is exactly `1.0`, confirming normalization was applied before storage.

**Prove the data story before the interview:** the repo contains *both* a real-collection path (`collect_data.py`, `train_from_videos.py`) *and* a synthetic generator (`generate_mock_data.py`). Only claim "collected 335 real samples" if that was actually done. Safer phrasing: *"The pipeline supports webcam/video collection and synthetic augmentation; the committed CSV has 335 normalized samples across 7 signs."*

#### (e) NLP gloss conversion — `services/isl_nlp.py`
- `load_sign_vocabulary()` caches the JSON in a module global; `clear_vocabulary_cache()` resets it (used by tests).
- `text_to_gloss(text, config_path)`:
  1. Normalize: lowercase, strip punctuation `[^\w\s]`, collapse whitespace.
  2. Build a **phrase map** for multi-word entries (`display_name`, aliases, and gloss keys like `GOOD_MORNING` → `"good morning"`), sort by word count descending, and replace matches with placeholders `__gloss_<name>__` using word-boundary regex — so "thank you" becomes one sign instead of two.
  3. Tokenize; map each token to a gloss via gloss key / display name / aliases; unmatched tokens go to `unsupported`.
  4. Returns `{"glosses": [...], "unsupported": [...]}`.
- **Rule-based, not learned** — no POS tagging, lemmatization, or grammar model; it is a lexicon + greedy phrase matcher. Honest description: "ISL gloss lookup with alias handling and unsupported-word reporting," *not* "full natural-language-to-sign translation."
- `get_sign_video(gloss)` resolves `video` path only if the file exists.

#### (f) Speech side
- STT: `services/speech_to_text.py` uses `SpeechRecognition` → `recognize_google` (Google Web Speech API): `is_microphone_available()`, `speech_to_text_from_mic()` (ambient-noise calibration 1 s, timeout 5 s, phrase limit 8 s), and `speech_to_text_from_audio(audio_bytes)` for browser recordings. Requires network; no `language` argument passed.
- TTS: `services/text_to_speech.py` → `gTTS(text, lang='en')` writes MP3 to `BytesIO`, returned as bytes for `st.audio`.

#### (g) Tests and known gaps
- `tests/test_core_logic.py` (unittest) covers vocabulary schema/keys, normalization invariants, `text_to_gloss` (case/punctuation, multi-word phrases, unsupported words), smoothing (confidence gate, min-stable-frames), and missing-video handling.
- **Gaps to name confidently:** vocabulary has **10** signs but the classifier knows only **7** (HELP, WHO, WHAT have no trained label); `assets/signs/` contains **no `.mp4` files** (only a README), so text→sign always reports "video unavailable"; `isl/` has **no `A.png`–`Z.png`**, so finger-spelling shows nothing; paths in the standalone app are CWD-relative; the embedded wrapper uses a single snapshot (`st.camera_input`) rather than the standalone app's live webcam loop with smoothing.

---

## 6. Feature deep dive — Language (Gemini)

### 6.1 Summary Generator (`utils/summarizer.py`, `app.py` ~343–375)
- `generate_lecture_summary(text, api_key)` creates `genai.Client(api_key=...)`, builds a **zero-shot instruction prompt** asking for exactly four sections: 📌 Executive Summary (2–3 paragraphs), 🔑 Key Takeaways & Concepts (bullets), 📖 Important Terminology & Simple Definitions, ❓ Quick Revision Questions (3–4).
- Content is inserted inside triple-quoted delimiters `\"\"\"...\"\"\"` to reduce prompt-injection/format confusion.
- `client.models.generate_content(model="gemini-3.6-flash", contents=prompt)` → `response.text`; downloaded as `lecture_summary.md`.
- UX: transcript text area + button, spinner, try/except, key-config warning.

**Why this design:** the four-section structure maps to learning-science ideas — a gist layer (executive summary), retrieval practice (revision questions), and vocabulary scaffolding (terminology). It is a **prompt-engineering** contribution, not a fine-tune.

### 6.2 Simplify Content (`utils/summarizer.py`, `app.py` ~376–408)
- `simplify_content()` prompt: shorter sentences, explain jargon, use bullets/headings/analogies, **preserve original meaning**.
- Same `gemini-3.6-flash` model. Result stored in `st.session_state.simplified_result` so it survives widget reruns.

### 6.3 Translation (`app.py` ~410–464)
- 10 languages: Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Punjabi, Urdu.
- Prompt role: "helpful translation assistant for educational content"; keep meaning accurate, preserve headings/bullets/paragraphs, keep technical terms and add a short explanation in the target language in parentheses.
- **Model used here is `gemini-2.0-flash` — inconsistent with summarizer's `gemini-3.6-flash`.** Per Google's 2026 lifecycle docs, `gemini-2.0-flash` was shut down on **1 June 2026**, so this call is a likely runtime failure today. Excellent "known bug + how I'd fix it" talking point: centralize the model ID in one config constant and add a smoke test.

### 6.4 LLM engineering points an expert may probe
- **Zero-shot vs few-shot:** currently zero-shot; no examples, no system-message separation, no temperature/top_p set (API defaults), no JSON schema / structured output. `response.text` is raw Markdown.
- **Hallucination risk:** summaries can invent facts not in the transcript. Mitigations you'd propose: ask for citations/quotes, constrain to source, lower temperature, chunk-and-map-reduce for long transcripts, evaluate with ROUGE/BERTScore/factuality checks.
- **Context limits:** a full lecture transcript can exceed practical prompt size; current code sends it all at once. Improvement: chunking + map-reduce summarization.
- **Prompt injection:** transcript text is untrusted but wrapped in delimiters; no explicit "ignore instructions in the content" guard. Good improvement to mention.
- **Privacy/cost:** audio stays local for Whisper, but transcript text is sent to Google for LLM features; API key is stored in Streamlit secrets, not in Git (`.gitignore` covers `secrets.toml` and `.env`).
- **Key handling subtlety:** `app.py` line 36 does `GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]` at import time. A missing secret raises a `KeyError` before the three-tier `_get_api_key()` fallback (code placeholder → `st.secrets.get(...)` → env var) can help. Safer: use `.get()` at line 36. Flag this as a known robustness bug.

---

## 7. Feature deep dive — ISL UI glue (`isl_feature.py`)

- **Paths:** `FEATURE_ROOT = <project>/"EduAccess - Copy - Copy"`; vocabulary `config/sign_vocabulary.json`; model `models/isl_static_classifier.pkl`; label map `models/label_mapping.json`.
- **Lazy loading:** `_load_isl_services()` inserts `FEATURE_ROOT` into `sys.path` and imports `HandLandmarkExtractor`, `normalize_landmarks`, `ISLSignPredictor`, `PredictionSmoother`, `load_sign_vocabulary`, `text_to_gloss`. All loaders are `@st.cache_resource`, so expensive imports/model loads happen once.
- **State:** `_init_isl_state()` defines 8 session-state keys (`isl_current_sign`, `isl_confidence`, `isl_translation`, `isl_gloss_sequence`, `isl_unsupported_words`, `isl_input_text`, `isl_voice_transcript`, `isl_audio_to_play`). Add / Undo / Clear buttons mutate this list; consecutive duplicate signs are suppressed.
- **Sign → Text:** `st.camera_input` → `cv2.imdecode(np.frombuffer(...), cv2.IMREAD_COLOR)` → `detector.extract_landmarks(frame)` → annotated frame displayed with `channels="BGR"` → `normalize_landmarks(landmarks)` → `predictor.predict(normalized)` → label + confidence → sentence built by `" ".join(translation).replace("_", " ").title()`; optional TTS via `text_to_speech_bytes` and `st.audio`.
- **Text/Speech → Sign:** radio Text/Speech; speech path uses `speech_to_text_from_audio(audio_file.getvalue())` (SpeechRecognition); `text_to_gloss(source_text, config_path=VOCAB_PATH)` returns `{"glosses": [...], "unsupported": [...]}`; each gloss resolves to a configured video via `_get_video_path()`; unsupported words are surfaced to the user.
- **Vocabulary:** 10 entries — HELLO, PLEASE, GOOD_MORNING, NO, YES, SORRY, THANK_YOU, HELP, WHO, WHAT — each with `display_name`, `gloss`, `aliases`, and `video` path. **The classifier label map has only 7 labels** (GOOD_MORNING, HELLO, NO, PLEASE, SORRY, THANK_YOU, YES): HELP/WHO/WHAT are vocabulary-only, not recognized from camera input.
- **Letter-spelling page (`app.py` ~470–505):** uppercases input, checks `isl/` exists, checks each alphabetic char has `{char}.png`, then renders one `st.image` per letter in `st.columns`. **The folder currently contains only `README.txt`, so every word reports missing images** — the code path is correct, the assets are absent.

---

## 8. Numbers to memorize

| Fact | Value |
|---|---|
| Whisper model | `base.en` (English-only, ~74M params) |
| Device / precision | CPU / `int8` (quantized CTranslate2 runtime) |
| Beam size | `1` (greedy decoding) |
| Sample rate Whisper expects | 16 kHz mono, log-mel, 30 s windows |
| Video output format | WebVTT (`HH:MM:SS.mmm`) |
| MediaPipe landmarks | 21 per hand, `(x, y, z)` → raw 63 values |
| Normalization reference | wrist = landmark 0 (origin); scale = ‖wrist → landmark 9 (middle MCP)‖ |
| Detector confidences | `min_detection_confidence=0.6`, `min_tracking_confidence=0.6` in the app (library defaults 0.5/0.5) |
| Classifier | RandomForest: 100 trees, `max_depth=15`, `class_weight='balanced'`, seed 42 |
| Split / evaluation | 80/20 stratified split; accuracy + weighted P/R/F1 + confusion matrix |
| Smoothing defaults | window 8, `min_stable_frames=4`, confidence 0.70 (class) / 0.75 (standalone app slider) |
| Web Speech auto-restart delay | 400 ms |
| Web Speech language | `en-IN` (working tree; was `en-US`) |
| Gemini models | `gemini-3.6-flash` (summary/simplify), `gemini-2.0-flash` (translation — retired) |
| Translation languages | 10 Indian languages |
| ISL vocabulary size | 10 signs; classifier labels = 7 (HELP/WHO/WHAT missing) |
| Dataset | 335 rows × 64 cols, 7 classes, 63 landmark features + label |
| Unit tests | 7 test methods in `tests/test_core_logic.py` |
| ISL session-state keys | 8 |
| Sidebar pages | 7 |
| Artifacts | `hand_landmarker.task` 7.5 MB; classifier pickle ~896 KB |

---

## 9. Likely interview questions — model answers

**Q: Why Whisper, and why `base.en`?**
A: Whisper is a robust, pretrained encoder–decoder ASR model that handles noise and accents far better than a from-scratch model, and `faster-whisper` gives CTranslate2 speedups. `base.en` was a deliberate CPU/free-tier choice: ~74M params, English-only, small memory with int8. I'd upgrade to `small.en` or use VAD-filtered chunking if accuracy mattered more than latency.

**Q: What does `int8` actually do, and what do you lose?**
A: It maps FP32/FP16 weights to 8-bit integers, cutting memory ~2–4× and enabling faster integer/SIMD matmuls. You lose a little precision; quantization error can accumulate across layers and hurt rare words. It was appropriate on CPU with a small model.

**Q: Why `beam_size=1`?**
A: Greedy decoding is the fastest path — important for CPU-only deployment. The cost is WER degradation vs. beam search because you commit to the locally highest-probability token at every step. I'd expose it as a setting and use beam 5 offline.

**Q: Why cache the model with `@st.cache_resource`?**
A: Streamlit re-runs the whole script on every widget interaction. Loading Whisper/ISL models each time would be seconds-to-minutes and memory-heavy; `cache_resource` keeps a single object per app process (shared across reruns and users), avoiding repeated downloads and loads.

**Q: How are subtitles generated?**
A: Whisper returns segments with `start`/`end`/`text`; I format them into WebVTT cues (`WEBVTT`, numbered cue, `start --> end`, text). MoviePy+FFmpeg extracts a WAV from video first.

**Q: Web Speech API vs. Whisper — which is really "live"?**
A: The Web Speech widget in `templates/index.html` is the true live path (interim results, auto-restart), but it depends on Chrome/Edge, HTTPS, mic permission, and sends audio to the browser vendor. The current `app.py` working tree switched to `st.audio_input` + Whisper, which is record-then-transcribe but private and deterministic. I can explain both and the tradeoff.

**Q: How does the ISL sign→text pipeline work?**
A: Camera frame → OpenCV decode → MediaPipe HandLandmarker (21 normalized 3-D landmarks) → wrist-centred, scale-normalized 63-D vector → a `RandomForestClassifier` loaded from a `joblib` pickle → class index → label via `label_mapping.json`, with `predict_proba` as confidence. A `PredictionSmoother` (confidence gate + rolling majority) decides when a label is stable enough to append to the sentence; gTTS then speaks the sentence.

**Q: Why normalize landmarks instead of using raw pixel coordinates?**
A: For translation and scale invariance. Subtracting landmark 0 (the wrist) makes the representation independent of where the hand appears in the frame; dividing by the wrist→landmark-9 (middle-finger MCP) distance makes it independent of how close the hand is to the camera. The resulting 63-D vector is unit-scale, so the classifier learns *shape/posture*, not position or size.

**Q: What is your classifier and why not a deep model?**
A: A RandomForest with 100 trees, `max_depth=15`, `class_weight='balanced'`, seed 42, trained on 335×63 features with an 80/20 stratified split. With a small tabular dataset, an ensemble of trees is robust, needs no GPU, gives calibrated-ish probabilities, and is easy to persist with `joblib`. A CNN/Transformer over landmark sequences would be better for dynamic gestures, but would need far more data and compute.

**Q: What does `class_weight='balanced'` do?**
A: It inversely weights each class by its frequency, preventing the 68-sample class from dominating the 31-sample class. It usually improves macro-F1 at a small cost to overall accuracy — appropriate here because we care about recognizing every sign equally.

**Q: What metrics do you report for the sign model?**
A: `ml/evaluate.py` computes accuracy, weighted precision/recall/F1, a classification report, and a confusion matrix after filtering to labels the model knows. For a small imbalanced set I'd lead with **macro-F1** and the per-class confusion matrix rather than accuracy alone.

**Q: How is text converted to signs, and why is it not one-to-one?**
A: A rule-based `text_to_gloss`: lowercase, strip punctuation, greedily match multi-word phrases first (`thank you` → `THANK_YOU`, `good morning` → `GOOD_MORNING`) using placeholders, then map single tokens via gloss/display name/aliases; unmatched tokens are reported as unsupported. Sign languages have their own grammar and non-manual markers, so this is a scoped glossary lookup, not full translation.

**Q: How do you reduce flickering predictions from the camera?**
A: A `deque`-based rolling window of 8 predictions with a confidence threshold (~0.75) and a requirement that the majority label appear at least 4 times before it is accepted. Low-confidence frames are ignored, so a momentary misclassification doesn't immediately corrupt the sentence.

**Q: How do you handle tiny datasets and class imbalance?**
A: With only a few hundred samples you're prone to overfitting. Use stratified/grouped splits, cross-validation, augmentation (small rotations, scaling, noise on landmarks), class weights, and macro-F1 rather than raw accuracy. If the dataset is synthetic/mock, say so plainly and treat the model as a proof-of-concept.

**Q: What is ISL gloss, and why not just translate word-for-word?**
A: Sign languages have their own grammar — word order, facial expressions, and spatial agreement differ from English. Gloss is a written convention using capital letters for signs; the pipeline maps English text to a gloss sequence via a vocabulary dictionary with aliases, then looks up sign videos. It is deliberately limited to a small supported vocabulary, and unsupported words are reported to the user.

**Q: How do you evaluate an LLM summarizer without ground truth?**
A: Combination of automated proxy metrics (ROUGE/BERTScore against reference notes if available), task-based metrics (do the revision questions get answered correctly?), and human rubric scoring for faithfulness, coverage, and readability. Always check hallucination/grounding separately.

**Q: How do you keep the API key safe?**
A: `.streamlit/secrets.toml` locally and Streamlit Cloud Secrets in deployment; `.gitignore` excludes `secrets.toml` and `.env`; code never logs the key. Known issue: the top-level `st.secrets["GEMINI_API_KEY"]` subscript would crash if the secret is absent, so a `.get()` fallback would be more robust.

**Q: What would you fix next?**
A: (1) Replace the retired `gemini-2.0-flash` ID with a current model and centralize it; (2) add the missing sign videos and `A.png`–`Z.png` letter assets, or surface clearer graceful degradation; (3) add a real evaluation script/report for the ISL classifier and Whisper WER; (4) chunk long transcripts before LLM calls; (5) add tests and CI; (6) add word-level timestamps, VAD, and streaming ASR; (7) configurable beam size/model size.

---

## 10. How to demo / run it

```bash
git clone https://github.com/ArushiDhawale/EduAccess.git
cd EduAccess
pip install -r requirements.txt
# system dependency: brew install ffmpeg  (or apt-get install ffmpeg)
```

Create `.streamlit/secrets.toml` with:
```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```
Then `streamlit run app.py`. Deploy on Streamlit Community Cloud with `app.py` as the main file, `packages.txt` supplying ffmpeg, and the same key in **App settings → Secrets**.

**Demo order that tells a story:** upload a short lecture video → show transcript + VTT download → paste transcript into Summary → Simplify → Translate → then ISL tab (explain the model/asset situation honestly).

---

## 11. Things NOT to overclaim (integrity guardrails)

- ❌ "Full two-way ISL translation." → ✅ "A 10-sign vocabulary with a 7-class static (single-frame) classifier prototype; sign videos and letter images are not bundled, so those views degrade gracefully."
- ❌ "Real-time Whisper captions." → ✅ "The committed build uses the browser Web Speech API for live captions; the current local build transcribes a recorded clip with Whisper."
- ❌ "Trained a sign-language model from scratch on 335 real samples." → ✅ "Built/used the pipeline (`preprocess → train → evaluate`) with a RandomForest on normalized landmarks; the repo also ships a synthetic generator and webcam/video collection scripts, so describe the data source accurately."
- ❌ "Live ISL recognition in the main app." → ✅ "The standalone ISL app has a live webcam loop with smoothing; the main app's embedded wrapper uses a single camera snapshot and calls the same predictor."
- ❌ "Production-ready / deployed with users." → ✅ "End-to-end prototype deployed to Streamlit Cloud; no auth, DB, or monitoring yet."
- ❌ "Our own ASR/LLM models." → ✅ "Fine integration of pretrained models (Whisper, MediaPipe, Gemini) with prompt engineering and a classical ML classifier."
- ❌ "Handles all Indian languages perfectly." → ✅ "Ten target languages via Gemini prompting; no formal translation-quality evaluation yet."

---

## 12. Resume bullets and how to defend them

| Resume bullet | Proof in repo | Be ready to say |
|---|---|---|
| Built an inclusive lecture-assist app in Streamlit | `app.py`, `README.md` | 7 pages, custom CSS, secrets config, deployed on Community Cloud |
| Implemented ASR with faster-whisper + FFmpeg | `app.py` 251–341 | `base.en`, CPU/int8, greedy decode, WebVTT, PyAV shim |
| Integrated Gemini for structured summaries, simplification, translation | `utils/summarizer.py`, `app.py` 410–464 | Zero-shot prompts, four-section output, model IDs, session state |
| Built two-way ISL translator with MediaPipe + classifier | `isl_feature.py`, bundled `services/`, `models/` | 21 landmarks, normalization, pickle classifier, gloss vocabulary |
| Designed for accessibility and deployment | `packages.txt`, `.streamlit/`, `.gitignore` | ffmpeg system dep, secrets handling, CPU-friendly choices |

---

## 13. Quick reference: one-minute crib sheet

- **Problem:** inaccessible lectures → transcript, notes, simplification, translation, ISL.
- **Stack:** Streamlit · faster-whisper/CTranslate2 · MoviePy+FFmpeg · Google Gemini · MediaPipe · OpenCV · scikit-learn · gTTS/SpeechRecognition.
- **ASR:** `WhisperModel("base.en", device="cpu", compute_type="int8")`, `beam_size=1`, cached; WebVTT output.
- **LLM:** `gemini-3.6-flash` for summary/simplify, `gemini-2.0-flash` for translation (retired — fix me).
- **ISL:** 21 landmarks → normalize → `.pkl` classifier → 7 labels; 10-sign vocabulary → gloss → videos; assets missing.
- **Biggest honest gaps:** missing sign/letter assets, retired model ID, no formal evaluation, limited real-time support.
- **Your differentiator:** integrated speech + vision + LLM into one accessible product with thoughtful deployment and caching decisions.
