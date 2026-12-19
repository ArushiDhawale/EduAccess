import os
import streamlit as st
import tempfile
from moviepy import VideoFileClip
from faster_whisper import WhisperModel

# Compatibility fix: some PyAV versions don't accept metadata_errors in av.open(),
# but faster-whisper passes it. Retry av.open without that argument when needed.
try:
    import av as _av

    _original_av_open = _av.open

    def _safe_av_open(*args, **kwargs):
        try:
            return _original_av_open(*args, **kwargs)
        except TypeError as e:
            if "metadata_errors" in str(e) and "metadata_errors" in kwargs:
                kwargs.pop("metadata_errors", None)
                return _original_av_open(*args, **kwargs)
            raise

    _av.open = _safe_av_open
except Exception:
    pass
from utils.summarizer import generate_lecture_summary, simplify_content
from isl_feature import render_isl_translator
import streamlit.components.v1 as components

# ============================================================
# 🔑 GEMINI API KEY
# Recommended (deployed): set GEMINI_API_KEY in Streamlit Secrets.
# Local option: paste your key below (keep the quotes).
# Example: GEMINI_API_KEY = "AIzaSy..."
# ============================================================
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

st.set_page_config(
    page_title="EduAccess",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Base */
    .stApp {
        background: linear-gradient(180deg, #f7f9fc 0%, #eef3fb 100%);
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1f3a5f 0%, #162b45 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * {
        color: #eef4fb;
    }
    [data-testid="stSidebar"] .stRadio label {
        padding: 4px 0;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.15);
    }

    /* Hero */
    .hero {
        background: linear-gradient(135deg, #2b6cb0 0%, #4c8fd6 50%, #6aa9e6 100%);
        color: white;
        padding: 28px 32px;
        border-radius: 18px;
        box-shadow: 0 10px 30px rgba(43, 108, 176, 0.18);
        margin-bottom: 1.25rem;
    }
    .hero h1 {
        margin: 0 0 8px 0;
        font-size: 2rem;
        color: white;
    }
    .hero p {
        margin: 0;
        font-size: 1.02rem;
        color: rgba(255,255,255,0.92);
    }

    /* Cards */
    .feature-card {
        background: #ffffff;
        border: 1px solid #e6edf5;
        border-radius: 14px;
        padding: 18px 18px 14px 18px;
        box-shadow: 0 4px 14px rgba(31, 58, 95, 0.06);
        min-height: 140px;
    }
    .feature-card h3 {
        margin: 0 0 8px 0;
        font-size: 1.05rem;
        color: #1f3a5f;
    }
    .feature-card p {
        margin: 0;
        color: #4a5f78;
        font-size: 0.95rem;
        line-height: 1.5;
    }

    /* Buttons */
    div.stButton > button {
        width: 100%;
        border-radius: 10px;
        border: none;
        background: #2b6cb0;
        color: white;
        font-weight: 600;
        padding: 0.6rem 1rem;
    }
    div.stButton > button:hover {
        background: #245d96;
        color: white;
    }

    /* Inputs */
    .stTextArea textarea, .stTextInput input {
        border-radius: 10px;
    }

    /* Section headings */
    .section-title {
        color: #1f3a5f;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .muted {
        color: #5f7288;
        margin-top: 0;
    }
</style>
""", unsafe_allow_html=True)

# Whisper Model Loader
@st.cache_resource
def load_whisper_model():
    return WhisperModel("base.en", device="cpu", compute_type="int8")

# Helper function to convert seconds to WebVTT timestamp format (HH:MM:SS.mmm)
def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

# Generate WebVTT content from Whisper segments
def generate_vtt(segments) -> str:
    vtt_content = "WEBVTT\n\n"
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)
        text = seg.text.strip()
        vtt_content += f"{i}\n{start} --> {end}\n{text}\n\n"
    return vtt_content

# Folder where the per-letter ISL images live (A.png, B.png, ...)
ISL_DIR = os.path.join(os.path.dirname(__file__), "isl")

# Use the API key from code placeholder, Streamlit secrets, or environment variable.
def _get_api_key() -> str:
    # 1) Local/code placeholder (if user pasted a real key)
    key = (GEMINI_API_KEY or "").strip()
    if key and key != "PASTE_YOUR_GEMINI_API_KEY_HERE":
        return key
    # 2) Streamlit Cloud secrets
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    # 3) Environment variable fallback
    return (os.environ.get("GEMINI_API_KEY", "") or "").strip()

api_key = _get_api_key()
api_key_configured = bool(api_key) and api_key != "PASTE_YOUR_GEMINI_API_KEY_HERE"

with st.sidebar:
    st.markdown("## 📚 EduAccess")
    st.caption("Inclusive learning, made simpler.")

    page = st.radio(
        "Navigate",
        [
            "Home",
            "Audio Transcription",
            "Summary Generator",
            "Simplify Content",
            "Translation",
            "Two-Way ISL Translator",
            "Indian Sign Language"
        ]
    )

    st.markdown("---")
    st.markdown("### Status")
    if api_key_configured:
        st.success("Gemini AI: Ready")
    else:
        st.warning("Gemini API key not set")
        st.caption("Add your key in `app.py` (GEMINI_API_KEY).")

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>📚 EduAccess</h1>
        <p>An inclusive classroom assistant that turns lectures into accessible, easy-to-understand learning material.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### What you can do")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="feature-card">
            <h3>🎤 Transcribe Lectures</h3>
            <p>Upload audio/video for transcripts and subtitles, or use live speech-to-text during class.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="feature-card">
            <h3>📝 Summarize & Simplify</h3>
            <p>Turn long transcripts into structured notes and rewrite complex topics in simple language.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="feature-card">
            <h3>🌐 Translate & ISL</h3>
            <p>Translate content into regional languages and explore Indian Sign Language support.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    st.info("Tip: Use the sidebar to switch features. For AI features, add your Gemini API key in `app.py`.")

elif page == "Audio Transcription":

    st.markdown('<p class="section-title">🎤 Audio Transcription</p>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Upload a lecture recording or use live captions during class.</p>', unsafe_allow_html=True)

    tab_upload, tab_live = st.tabs(["📁 Upload Video/Audio", "🎙️ Live Lecture"])

    with tab_upload:
        media_file = st.file_uploader(
            "Upload Video or Audio",
            type=["mp4", "mov", "mkv", "mp3", "wav", "m4a"]
        )

        if media_file:
            file_extension = os.path.splitext(media_file.name)[1].lower()
            is_video = file_extension in [".mp4", ".mov", ".mkv"]

            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_media:
                temp_media.write(media_file.read())
                media_path = temp_media.name

            audio_path = media_path
            if is_video:
                audio_path = media_path.replace(file_extension, ".wav")

            with st.spinner("Processing media and transcribing..."):
                if is_video:
                    video_clip = VideoFileClip(media_path)
                    video_clip.audio.write_audiofile(audio_path, logger=None)
                    video_clip.close()

                model = load_whisper_model()
                segments_gen, _ = model.transcribe(audio_path, beam_size=1)
                segments = list(segments_gen)
                plain_text = " ".join([s.text.strip() for s in segments])

                vtt_text = None
                if is_video:
                    vtt_text = generate_vtt(segments)
                    vtt_path = media_path.replace(file_extension, ".vtt")
                    with open(vtt_path, "w", encoding="utf-8") as f:
                        f.write(vtt_text)

            st.success("Transcription complete!")

            if is_video:
                st.video(media_path, subtitles=vtt_path)
            else:
                st.audio(media_path)
                st.text_area("Transcript Output", value=plain_text, height=200)

            col1, col2 = st.columns(2)
            with col1:
                if is_video and vtt_text:
                    st.download_button(
                        label="📥 Download VTT Subtitle File",
                        data=vtt_text,
                        file_name="lecture_captions.vtt",
                        mime="text/vtt"
                    )
            with col2:
                st.download_button(
                    label="📥 Download Full Text Transcript",
                    data=plain_text,
                    file_name="lecture_transcript.txt",
                    mime="text/plain"
                )

    with tab_live:
        st.subheader("🎙️ Live Speech-to-Text")
        st.caption("Works best in Google Chrome on desktop. Allow microphone permission when prompted.")
        html_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
        if os.path.exists(html_path):
            with open(html_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            # Render via a plain iframe with explicit microphone permission.
            # (Streamlit component iframes can block mic/speech APIs unless allow is set.)
            import base64, html as _html
            data = base64.b64encode(html_content.encode("utf-8")).decode("utf-8")
            srcdoc = _html.escape(html_content, quote=True).replace("\r\n", "&#10;").replace("\n", "&#10;")
            st.markdown(
                f'<iframe srcdoc="{srcdoc}" allow="microphone *; clipboard-write *" '
                f'style="width:100%;height:720px;border:none;border-radius:12px;background:#f4f6f8;"></iframe>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p style="margin-top:8px;color:#5f7288;font-size:0.9rem;">If the button does not start, '
                f'<a href="data:text/html;charset=utf-8;base64,{data}" target="_blank" style="color:#2b6cb0;font-weight:600;">open Live Captions in a new tab</a> '
                f'and allow microphone access.</p>',
                unsafe_allow_html=True,
            )
        else:
            st.error("index.html not found in templates directory.")

elif page == "Summary Generator":

    st.markdown('<p class="section-title">📝 Summary Generator</p>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Turn a transcript into structured notes and revision questions.</p>', unsafe_allow_html=True)

    if not api_key_configured:
        st.warning("⚠️ Gemini API key is not configured. Add your key in `app.py` (GEMINI_API_KEY).")

    transcript = st.text_area(
        "Transcript",
        height=250
    )

    if st.button("Generate Summary"):
        if not api_key_configured:
            st.error("⚠️ Gemini API key is not configured. Add your key in `app.py` (GEMINI_API_KEY).")
        elif not transcript.strip():
            st.warning("Please enter a transcript to summarize.")
        else:
            with st.spinner("Generating summary..."):
                try:
                    summary = generate_lecture_summary(transcript, api_key)
                    st.markdown("### Summary Output")
                    st.write(summary)
                    st.download_button(
                        label="📥 Download Summary & Notes",
                        data=summary,
                        file_name="lecture_summary.md",
                        mime="text/markdown"
                    )
                except Exception as e:
                    st.error(f"Error generating summary: {str(e)}")

elif page == "Simplify Content":

    st.markdown('<p class="section-title">📖 Simplify Concepts</p>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Rewrite complex content into clear, student-friendly explanations.</p>', unsafe_allow_html=True)

    if not api_key_configured:
        st.warning("⚠️ Gemini API key is not configured. Add your key in `app.py` (GEMINI_API_KEY).")

    content = st.text_area(
        "Enter Content",
        height=250
    )

    if "simplified_result" not in st.session_state:
        st.session_state.simplified_result = ""

    if st.button("Simplify"):
        if not api_key_configured:
            st.error("⚠️ Gemini API key is not configured. Add your key in `app.py` (GEMINI_API_KEY).")
        elif not content.strip():
            st.warning("Please enter some content to simplify.")
        else:
            with st.spinner("Simplifying..."):
                try:
                    st.session_state.simplified_result = simplify_content(content, api_key)
                except Exception as e:
                    st.error(f"Error simplifying content: {str(e)}")

    st.text_area(
        "Simplified Content",
        value=st.session_state.simplified_result,
        height=250
    )

elif page == "Translation":

    st.markdown('<p class="section-title">🌐 Translation</p>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Translate lecture content into regional languages for better accessibility.</p>', unsafe_allow_html=True)

    if not api_key_configured:
        st.warning("⚠️ Gemini API key is not configured. Add your key in `app.py` (GEMINI_API_KEY).")

    language = st.selectbox(
        "Select Language",
        ["Hindi", "Marathi", "Tamil", "Telugu", "Bengali", "Gujarati", "Kannada", "Malayalam", "Punjabi", "Urdu"]
    )

    text = st.text_area(
        "Enter Text",
        height=200,
        placeholder="Paste lecture text or notes to translate..."
    )

    if "translated_result" not in st.session_state:
        st.session_state.translated_result = ""

    if st.button("Translate"):
        if not api_key_configured:
            st.error("⚠️ Gemini API key is not configured. Add your key in `app.py` (GEMINI_API_KEY).")
        elif not text.strip():
            st.warning("Please enter text to translate.")
        else:
            with st.spinner(f"Translating to {language}..."):
                try:
                    from google import genai
                    client = genai.Client(api_key=api_key)
                    prompt = f"""
                    You are a helpful translation assistant for educational content.
                    Translate the following text into {language}.
                    - Keep the meaning accurate and clear for students.
                    - Preserve formatting (headings, bullet points, paragraphs) where possible.
                    - If there are technical terms, keep the term and add a short {language} explanation in parentheses when helpful.

                    Text:
                    \"\"\"{text}\"\"\"
                    """
                    response = client.models.generate_content(
                        model="gemini-2.0-flash",
                        contents=prompt
                    )
                    st.session_state.translated_result = response.text
                except Exception as e:
                    st.error(f"Error translating content: {str(e)}")

    st.text_area(
        "Translated Output",
        value=st.session_state.translated_result,
        height=250
    )

elif page == "Two-Way ISL Translator":

    render_isl_translator()

elif page == "Indian Sign Language":

    st.header("🤟 Indian Sign Language")

    word = st.text_input(
        "Enter Word"
    ).strip().upper()

    if st.button("Show ISL"):
        if not word:
            st.warning("Please enter a word first.")
        elif not os.path.isdir(ISL_DIR):
            st.error(
                f"Couldn't find the '{os.path.basename(ISL_DIR)}' folder next to app.py. "
                "Make sure it's uploaded alongside your script."
            )
        else:
            missing = [ch for ch in word if ch.isalpha() and
                       not os.path.isfile(os.path.join(ISL_DIR, f"{ch}.png"))]

            if missing:
                st.error(
                    "No sign image found for: " + ", ".join(sorted(set(missing))) +
                    ". Add the matching PNG files to the isl/ folder."
                )
            else:
                st.write(f"Showing signs for **{word}**:")
                letters = [ch for ch in word if ch.isalpha()]
                cols = st.columns(len(letters)) if letters else []
                for col, ch in zip(cols, letters):
                    with col:
                        st.image(
                            os.path.join(ISL_DIR, f"{ch}.png"),
                            caption=ch,
                            use_container_width=True
                        )
