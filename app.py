import streamlit as st
import streamlit.components.v1 as components
import os
import io
import time
import numpy as np
import sounddevice as sd
import asyncio
from pathlib import Path
from dotenv import load_dotenv

# Import our modular components
from stt.sarvam_stt import speech_to_text
from tts.sarvam_tts import text_to_speech
from tts.indicf5_tts import text_to_speech_local
from vad.silero_vad import get_speech_segments
from backend import voice_pipeline
from pipeline import run_pipeline, clear_history

load_dotenv()

st.set_page_config(page_title="Voice AI Suite", page_icon="🌤️", layout="wide")

# Premium Aesthetics
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    .main { background: radial-gradient(circle at top right, #1a1c2c, #0d0e14); color: #e0e0e0; }
    
    .stTabs [data-baseweb="tab-list"] { gap: 8px; background-color: transparent; }
    .stTabs [data-baseweb="tab"] {
        height: 50px; border-radius: 12px 12px 0 0; background-color: #161a24;
        color: #888 !border; padding: 10px 25px; transition: all 0.3s;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563eb !important; color: white !important; font-weight: 600;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.3);
    }
    
    .stButton>button {
        width: 100%; border-radius: 12px; height: 3.2em; font-weight: 600;
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white; border: none; transition: transform 0.2s, box-shadow 0.2s;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(37, 99, 235, 0.4); }
    
    .card { background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.1); padding: 25px; border-radius: 20px; backdrop-filter: blur(10px); }
    
    .stTextInput>div>div>input, .stTextArea>div>textarea { background-color: #0f172a; color: white; border-radius: 12px; border: 1px solid #334155; }
    
    h1, h2, h3 { color: #f8fafc; font-weight: 800; }
    
    .status-text { color: #94a3b8; font-size: 0.9em; margin-bottom: 10px; }
    </style>
    """, unsafe_allow_html=True)

# Shared configuration
SUPPORTED_LANGUAGES = {
    "Hindi": "hi-IN",
    "English": "en-IN",
    "Bengali": "bn-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Marathi": "mr-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Gujarati": "gu-IN",
    "Punjabi": "pa-IN",
    "Assamese": "as-IN",
    "Odia": "or-IN"
}

SARVAM_V3_SPEAKERS = ["aditya", "ritu", "priya", "neha", "rahul", "pooja", "rohan", "shreya", "amit", "dev"]
SARVAM_V2_SPEAKERS = ["anushka", "abhilash", "manisha", "vidya", "arya", "hitesh"]

st.title("🌤️ SkyVoice AI Suite")
st.markdown("Modern Multilingual Voice Assistant with Sarvam AI & AI4Bharat")
st.markdown("---")

# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/microphone.png", width=60)
st.sidebar.title("Configuration")

# API Key verification
api_key = os.getenv("SARVAM_API_KEY")
if not api_key:
    st.sidebar.error("❌ SARVAM_API_KEY missing in .env")
else:
    st.sidebar.success(f"✅ Sarvam API Connected")

tts_engine = st.sidebar.radio("Active TTS Engine", ["Cloud (Sarvam AI)", "Local (AI4Bharat IndicF5)"])

if tts_engine == "Local (AI4Bharat IndicF5)":
    st.sidebar.markdown("### 🧬 Voice Cloning")
    st.sidebar.info("Upload a 5-10s clip to clone a voice locally.")
    ref_voice = st.sidebar.file_uploader("Reference wav", type=["wav"])
    if ref_voice:
        os.makedirs("assets", exist_ok=True)
        with open("assets/reference.wav", "wb") as f:
            f.write(ref_voice.read())
        st.sidebar.success("🧬 Voice signature updated.")

tab1, tab2, tab3, tab4 = st.tabs(["🎙️ Transcribe", "🔊 Synthesize", "🤖 AI Agent", "🔍 VAD Lab"])

# Initialize session messages if not present
if "messages" not in st.session_state:
    st.session_state.messages = []

# ─── TAB 1: SPEECH TO TEXT ────────────────────────────────────────────────
with tab1:
    st.header("Speech to Text")
    st.info("Powered by Sarvam Saaras:v3 with Silero VAD silence stripping.")
    
    st_col1, st_col2 = st.columns([1, 1])
    
    with st_col1:
        st.subheader("📁 Batch File Upload")
        st_lang_label = st.selectbox("Audio Language", list(SUPPORTED_LANGUAGES.keys()), key="stt_file_lang")
        uploaded_file = st.file_uploader("Upload MP3 / WAV", type=["mp3", "wav"], key="stt_upload")
        
        if uploaded_file is not None:
            st.audio(uploaded_file)
            if st.button("🚀 Process File"):
                with st.spinner("Analyzing audio segments..."):
                    audio_bytes = uploaded_file.read()
                    text = speech_to_text(
                        audio_bytes, 
                        filename=uploaded_file.name, 
                        mimetype=uploaded_file.type,
                        language_code=SUPPORTED_LANGUAGES[st_lang_label]
                    )
                    st.success("Analysis Complete")
                    st.text_area("Transcript:", value=text, height=200)

    with st_col2:
        st.subheader("🎤 Live Mic Capture")
        cap_lang = st.selectbox("Speech Language", list(SUPPORTED_LANGUAGES.keys()), key="stt_live_lang")
        duration = st.slider("Max Duration", 2, 20, 8)
        if st.button("⏺️ Start Capturing"):
            with st.spinner(f"Listening for {duration}s..."):
                text = voice_pipeline(language_code=SUPPORTED_LANGUAGES[cap_lang])
                st.markdown(f"**Transcription:**")
                st.info(text)

# ─── TAB 2: TEXT TO SPEECH ────────────────────────────────────────────────
with tab2:
    st.header("Text to Speech")
    
    txt_input = st.text_area("What should I say?", placeholder="Hello! I can speak many languages fluently...", height=120)
    
    c1, c2, c3 = st.columns(3)
    with c1:
        tts_lang_label = st.selectbox("Target Language", list(SUPPORTED_LANGUAGES.keys()), index=0)
    with c2:
        tts_model = st.selectbox("TTS Model", ["bulbul:v3", "bulbul:v2"])
    with c3:
        speakers = SARVAM_V3_SPEAKERS if tts_model == "bulbul:v3" else SARVAM_V2_SPEAKERS
        tts_speaker = st.selectbox("Voice Talent", speakers)
    
    if st.button("✨ Generate Audio"):
        if txt_input.strip():
            with st.spinner("Synthesizing..."):
                target_code = SUPPORTED_LANGUAGES[tts_lang_label]
                if tts_engine == "Cloud (Sarvam AI)":
                    audio_out = text_to_speech(txt_input, target_language_code=target_code, speaker=tts_speaker, model=tts_model)
                else:
                    audio_raw, err = text_to_speech_local(txt_input)
                    if err:
                        st.error(f"Local Engine Error: {err}")
                        audio_out = None
                    else:
                        import scipy.io.wavfile as wavfile
                        buf = io.BytesIO()
                        wavfile.write(buf, 24000, audio_raw)
                        audio_out = buf.getvalue()

                if audio_out:
                    st.audio(audio_out, format="audio/wav")
                    st.download_button("📥 Save WAV", audio_out, "skyvoice_gen.wav", "audio/wav")
        else:
            st.warning("Input required.")

# ─── TAB 3: FULL AI AGENT ────────────────────────────────────────────────
with tab3:
    st.header("Virtual Streaming Agent")
    st.markdown("Conversational AI with low-latency streaming TTS.")
    
    # Display chat
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    st.divider()
    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        asst_lang_label = st.selectbox("Agent Language", list(SUPPORTED_LANGUAGES.keys()), key="asst_lang")
    with ac2:
        asst_model = st.selectbox("Voice Engine", ["bulbul:v3", "bulbul:v2"], key="asst_model")
    with ac3:
        asst_spk_list = SARVAM_V3_SPEAKERS if asst_model == "bulbul:v3" else SARVAM_V2_SPEAKERS
        asst_speaker = st.selectbox("Agent Voice", asst_spk_list, key="asst_speaker")

    btn_c1, btn_c2 = st.columns([1, 4])
    with btn_c1:
        if st.button("⚡ Start Turn"):
            # Placeholder for assistant message to append to later
            assistant_msg_container = None
            
            def handle_transcript(t):
                # Add to persistent history in the core pipeline
                pass

            def handle_response(sentence):
                # This runs while the agent is speaking
                # we don't use st.session_state here because we are in a thread
                pass
            
            with st.status("Agent active...", expanded=True) as status_box:
                progress_text = st.empty()

                # ── Waveform Visualizer (correctly embedded via components.html) ──
                waveform_html = Path("static/waveform.html").read_text(encoding="utf-8")
                components.html(waveform_html, height=110, scrolling=False)

                def on_state_update(s):
                    progress_text.markdown(f"**Status:** {s}...")
                
                engine_type = "local" if tts_engine == "Local (AI4Bharat IndicF5)" else "sarvam"
                
                # Execute pipeline turn
                asyncio.run(run_pipeline(
                    on_transcript=handle_transcript,
                    on_state=on_state_update,
                    speaker=asst_speaker,
                    language_code=SUPPORTED_LANGUAGES[asst_lang_label],
                    model=asst_model,
                    tts_engine=engine_type
                ))

                status_box.update(label="Turn complete!", state="complete", expanded=False)
            
            # Since pipeline appends to _conversation_history, we need to sync it back
            # or rely on pipeline.py's global history.
            # Actually, let's just use the global history for now.
            from pipeline import _conversation_history
            st.session_state.messages = list(_conversation_history)
            st.rerun()

    with btn_c2:
        if st.button("🧹 Reset Board"):
            clear_history()
            st.session_state.messages = []
            st.rerun()

# ─── TAB 4: VAD LAB ──────────────────────────────────────────────────────
with tab4:
    st.header("Visual VAD Diagnostics")
    lab_file = st.file_uploader("Diagnosis target", type=["wav", "mp3"], key="lab_upload")
    
    if lab_file:
        import librosa
        st.audio(lab_file)
        if st.button("🔬 Execute Scan"):
            y, sr = librosa.load(lab_file, sr=16000)
            segs = get_speech_segments(y)
            if segs:
                st.success(f"{len(segs)} segments isolated.")
                rows = []
                for i, s in enumerate(segs):
                    rows.append({
                        "Burst": i + 1,
                        "Start (s)": round(s['start']/16000, 2),
                        "End (s)": round(s['end']/16000, 2),
                        "Length (s)": round((s['end']-s['start'])/16000, 2)
                    })
                st.dataframe(rows, use_container_width=True)
            else:
                st.warning("Absolute silence.")

st.sidebar.markdown("---")
st.sidebar.caption("System Status: v1.3 Robust")
st.sidebar.caption("Modules: Silero-VAD, Sarvam-STT, F5-TTS")