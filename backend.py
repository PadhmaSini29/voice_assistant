from audio.recorder import record_audio
from vad.silero_vad import detect_speech
from stt.sarvam_stt import speech_to_text
from tts.sarvam_tts import text_to_speech
import sounddevice as sd


def voice_pipeline(language_code="hi-IN"):

    audio = record_audio()

    if not detect_speech(audio):
        return "No speech detected"

    text = speech_to_text(audio, language_code=language_code)

    response = f"You said: {text}"

    audio_out = text_to_speech(response)

    if audio_out:
        # Note: sounddevice.play usually expects numpy arrays. 
        # For Streamlit use, we use st.audio which handles bytes.
        # If running as a standalone script, you'd need to decode this.
        pass 

    return text