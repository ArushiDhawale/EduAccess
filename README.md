# EduAccess

EduAccess is an inclusive classroom learning assistant built with Streamlit. It helps make lectures and study material more accessible by combining transcription, live captions, AI-powered summaries, content simplification, translation, and Indian Sign Language (ISL) support in one place.

## Why EduAccess

Classroom content is not always easy to access for every learner. EduAccess is designed to reduce that gap by helping students:

- convert lecture audio/video into readable text,
- follow along with live captions,
- understand long or complex content through summaries and simplified explanations,
- translate learning material into regional languages,
- explore sign-language-based learning support.

## Features

### 1. Audio/Video Transcription
- Upload lecture recordings in common formats:
  - Video: `.mp4`, `.mov`, `.mkv`
  - Audio: `.mp3`, `.wav`, `.m4a`
- Generates a transcript using `faster-whisper`.
- For video uploads, creates a downloadable `.vtt` subtitle file.
- Provides a downloadable plain-text transcript.

### 2. Live Lecture Speech-to-Text
- Browser-based live captioning for classroom use.
- Uses the Web Speech API (best supported in Google Chrome on desktop).
- Includes controls to start/stop/clear captions and download the transcript.

### 3. AI Summary Generator
- Converts lecture transcripts or study material into structured notes.
- Output includes:
  - Executive summary
  - Key takeaways
  - Important terminology/definitions
  - Quick revision questions
- Powered by Google Gemini.

### 4. Simplify Content
- Rewrites complex content into simpler, easier-to-understand language.
- Preserves meaning while improving clarity for diverse learning needs.
- Powered by Google Gemini.

### 5. Translation
- Translates educational text into multiple Indian languages (including Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Punjabi, Urdu).
- Designed to keep meaning clear and preserve formatting where possible.
- Powered by Google Gemini.

### 6. Two-Way ISL Translator
- **Sign to Text/Speech:** captures a hand sign from camera input, extracts landmarks, and predicts an ISL sign using the included model pipeline.
- **Text/Speech to Sign:** converts text (or recorded speech) into an ISL gloss sequence and displays matching sign media where available.
- Built on the reusable services in `isl_feature.py` and the bundled `EduAccess - Copy - Copy/` module.

### 7. Indian Sign Language (Word Spelling View)
- Displays letter-by-letter ISL images for a typed word.
- Uses PNG images from the local `isl/` folder (e.g., `A.png`, `B.png`, ...).

## Tech Stack

- **Frontend/App:** Streamlit
- **Transcription:** faster-whisper (Whisper)
- **Video/Audio processing:** MoviePy + FFmpeg
- **AI features:** Google Gemini (`google-genai`)
- **ISL/ML utilities:** MediaPipe, OpenCV, NumPy, scikit-learn, joblib
- **Speech utilities (ISL module):** SpeechRecognition, gTTS

## Project Structure

```text
EduAccess/
├── app.py                         # Main Streamlit application
├── requirements.txt               # Python dependencies
├── packages.txt                   # System packages for deployment (ffmpeg)
├── README.md                      # Project documentation
├── .streamlit/
│   └── config.toml                # Streamlit config
├── templates/
│   └── index.html                 # Live lecture speech-to-text UI (Web Speech API)
├── utils/
│   ├── __init__.py
│   └── summarizer.py              # Gemini summary/simplification helpers
├── isl_feature.py                 # Two-way ISL translator integration
├── isl/                           # Letter images for ISL spelling view (A.png, B.png, ...)
├── EduAccess - Copy - Copy/       # Bundled ISL assets/models/services
│   ├── assets/
│   ├── config/
│   ├── models/
│   └── services/
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.9+ (Python 3.10+ recommended)
- `ffmpeg` installed on your system (required for audio/video processing)
- A Gemini API key (for Summary, Simplify, and Translation features)
- Google Chrome recommended (for Live Lecture Speech-to-Text)

#### Install FFmpeg

- **macOS:** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt install ffmpeg`
- **Windows:** install FFmpeg and add it to your system PATH

### 1. Clone the repository

```bash
git clone https://github.com/ArushiDhawale/EduAccess.git
cd EduAccess
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API key

The AI-powered features (Summary, Simplify, Translation) require a Gemini API key.

#### Option A: Streamlit secrets (recommended)

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```

For Streamlit Community Cloud, add the same key in **App settings → Secrets**.

#### Option B: Environment variable

```bash
export GEMINI_API_KEY="your_gemini_api_key_here"
```

> Keep your API key private. Do not commit real keys to GitHub.

### 4. Run the app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## Deployment (Streamlit Community Cloud)

This project includes the files needed for Streamlit deployment:

- `requirements.txt` for Python dependencies
- `packages.txt` for system packages (`ffmpeg`)
- `.streamlit/config.toml` for app configuration

### Deploy steps

1. Push the project to GitHub.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and sign in.
3. Click **Create app** and select this repository/branch.
4. Set the main file path to `app.py`.
5. Add your key in **Advanced settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
6. Deploy.

## Usage Notes

- **First transcription may take longer** because the Whisper model is downloaded/loaded on first use.
- **Live lecture captions** depend on browser support for the Web Speech API and microphone permissions (Chrome recommended).
- **Video uploads** require FFmpeg for audio extraction.
- **ISL letter view** requires letter image files in `isl/` named `A.png` to `Z.png`.
- **Two-Way ISL Translator** depends on the bundled model/assets in `EduAccess - Copy - Copy/`. Some sign media/assets may need to be added for full coverage.

## Current Limitations

- Live speech-to-text behavior can vary by browser/device/network.
- ISL sign coverage depends on available trained labels and media assets.
- Large media files may take time to process on CPU-only environments.

## Future Improvements

- Improve live caption reliability and cross-browser support
- Add more robust translation and language options
- Expand ISL vocabulary and sign media coverage
- Add export options for combined notes (transcript + summary + translation)
- Add user authentication and saved session history

## Contributing

Contributions are welcome. If you'd like to improve EduAccess:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Open a pull request

## Acknowledgements

- [Streamlit](https://streamlit.io/)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [Google Gemini](https://ai.google.dev/)
- [MediaPipe](https://developers.google.com/mediapipe)

---

Built to make learning more accessible, one lecture at a time.
