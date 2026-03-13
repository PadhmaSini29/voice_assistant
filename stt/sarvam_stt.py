import requests
import os
import io
import numpy as np
from scipy.io import wavfile
from dotenv import load_dotenv
from audio.audio_utils import reduce_noise

load_dotenv()

API_KEY = os.getenv("SARVAM_API_KEY")


def speech_to_text(audio_data, filename="audio.wav", mimetype="audio/wav", sample_rate=16000, use_vad=True, language_code="hi-IN"):
    """
    Transcribes audio using Sarvam AI REST API.
    Can take bytes (valid WAV/MP3) or a numpy array (raw PCM).
    If use_vad is True, it will strip non-speech segments before sending to API.
    """
    url = "https://api.sarvam.ai/speech-to-text"

    if audio_data is None:
        return "Error: No audio data provided"

    # VAD cleanup
    if use_vad:
        try:
            from vad.silero_vad import get_speech_only
            import librosa
            
            # If it's bytes (from file upload), we need to load it into numpy first for VAD
            if not isinstance(audio_data, np.ndarray):
                # Load from bytes using librosa (handles mp3, wav, etc.)
                audio_np, _ = librosa.load(io.BytesIO(audio_data), sr=sample_rate)
            else:
                audio_np = audio_data
                
            # NEW: Noise Reduction
            audio_np = reduce_noise(audio_np, sample_rate=sample_rate)
            
            # Filter only speech
            audio_data = get_speech_only(audio_np, sample_rate=sample_rate)
            
            if audio_data.size == 0:
                return "No speech detected in audio."
        except Exception as e:
            # If VAD or librosa fail, we'll try to proceed with original audio_data
            # but note it was likely raw bytes.
            print(f"VAD preprocessing failed: {e}")

    headers = {
        "api-subscription-key": API_KEY
    }

    # If audio_data is a numpy array, convert it to WAV bytes
    if isinstance(audio_data, np.ndarray):
        # Ensure it's int16 for WAV if it's float32
        if audio_data.dtype == np.float32:
            # Normalize and scale to int16
            audio_data = (audio_data * 32767).clip(-32768, 32767).astype(np.int16)
        
        byte_io = io.BytesIO()
        wavfile.write(byte_io, sample_rate, audio_data)
        audio_bytes = byte_io.getvalue()
    else:
        # Assume it's already bytes (file content)
        audio_bytes = audio_data

    files = {
        "file": (filename, audio_bytes, mimetype)
    }

    data = {
        "model": "saaras:v3"
    }
    
    # Add language code if provided and not unknown
    if language_code and language_code != "unknown":
        data["language_code"] = language_code

    try:
        r = requests.post(url, headers=headers, files=files, data=data)
        if r.status_code == 200:
            response_json = r.json()
            if "transcript" in response_json:
                return response_json["transcript"]
            elif "text" in response_json:
                return response_json["text"]
            else:
                return f"Success, but unexpected format: {response_json}"
        else:
            return f"Error {r.status_code}: {r.text}"
    except Exception as e:
        return f"Request failed: {str(e)}"