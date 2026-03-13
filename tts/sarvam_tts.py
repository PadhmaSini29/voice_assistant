import requests
import os
import base64
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("SARVAM_API_KEY")

def text_to_speech(text, target_language_code="hi-IN", speaker="anushka", model="bulbul:v3"):
    """
    Generate audio from text using Sarvam AI TTS API.
    Returns bytes (WAV/MP3) on success, None on failure.
    """
    if not API_KEY:
        print("Error: SARVAM_API_KEY not found in environment.")
        return None

    # Using the text-to-speech endpoint from Sarvam documentation hints
    url = "https://api.sarvam.ai/text-to-speech"

    headers = {
        "api-subscription-key": API_KEY,
        "Content-Type": "application/json"
    }

    payload = {
        "inputs": [text],
        "target_language_code": target_language_code,
        "speaker": speaker,
        "pace": 1.0,
        "speech_sample_rate": 8000,
        "enable_preprocessing": True,
        "model": model
    }

    try:
        r = requests.post(url, json=payload, headers=headers)
        if r.status_code != 200:
            print(f"Error from Sarvam AI TTS: {r.status_code} - {r.text}")
            return None
        
        # Sarvam REST API returns base64 encoded audio in the "audios" list
        response_data = r.json()
        if "audios" in response_data and len(response_data["audios"]) > 0:
            audio_base64 = response_data["audios"][0]
            return base64.b64decode(audio_base64)
        else:
            print(f"Unexpected response format from Sarvam: {response_data}")
            return None
            
    except Exception as e:
        print(f"Exception during Sarvam TTS: {e}")
        return None
