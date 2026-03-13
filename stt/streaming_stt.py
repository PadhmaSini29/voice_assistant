"""
Streaming STT via Sarvam AI WebSocket API
With automatic fallback to REST if WebSocket permissions (403) are denied.
"""

import asyncio
import json
import base64
import os
import numpy as np
import websockets
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY     = os.getenv("SARVAM_API_KEY")
WS_URL      = "wss://api.sarvam.ai/speech-to-text/ws"
REST_URL    = "https://api.sarvam.ai/speech-to-text"
DEFAULT_MODEL = "saaras:v3"
SAMPLE_RATE   = 16000

class StreamingSTT:
    def __init__(self, language_code: str = "hi-IN", model: str = DEFAULT_MODEL):
        self.language_code = language_code
        self.model         = model
        self.ws            = None
        self.transcript    = ""
        self._recv_task    = None
        self.use_fallback  = False
        self.buffer        = [] # Used if fallback active

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def connect(self):
        if not API_KEY: 
            raise ValueError("SARVAM_API_KEY is missing in .env")
        
        headers = {
            "api-subscription-key": str(API_KEY)
        }
        
        # Try adding common query parameters if headers/handshake is failing (common for 403 on some clients)
        connect_url = f"{WS_URL}?model={self.model}&api-subscription-key={API_KEY}"
        
        print(f"PIPELINE -> Attempting WebSocket: {WS_URL}?model={self.model}") # Masking key in logs

        
        try:
            self.ws = await websockets.connect(
                connect_url,
                additional_headers=headers,
                ping_interval=20,
                close_timeout=5,
            )
            
            # Initial configuration frame
            config = {
                "type": "config",
                "data": {
                    "sample_rate":    SAMPLE_RATE,
                    "encoding":       "pcm_s16le",
                    "model":          self.model,
                    "language_code":  self.language_code if self.language_code != "unknown" else "hi-IN"
                }
            }
                
            await self.ws.send(json.dumps(config))
            self._recv_task = asyncio.create_task(self._receive_loop())
            print("PIPELINE -> STT WebSocket Connected.")
        except Exception as e:
            # Handle 403 or other connection failures by switching to buffering mode
            print(f"PIPELINE -> WebSocket Handshake Failed (likely 403). Using REST Fallback Mode. Error: {e}")
            self.use_fallback = True
            self.ws = None

    async def _receive_loop(self):
        try:
            async for message in self.ws:
                data = json.loads(message)
                if data.get("type") == "transcript":
                    content = data.get("data", {})
                    self.transcript = content.get("text", self.transcript)
        except Exception:
            pass

    async def send_chunk(self, pcm_float32: np.ndarray):
        """Send to WebSocket or add to buffer if in fallback mode."""
        if self.use_fallback:
            self.buffer.append(pcm_float32.copy())
            return

        if not self.ws: return
        try:
            pcm_int16 = (pcm_float32 * 32767).clip(-32768, 32767).astype(np.int16)
            b64_audio = base64.b64encode(pcm_int16.tobytes()).decode()
            frame = {"type": "audio", "data": {"audio": b64_audio}}
            await self.ws.send(json.dumps(frame))
        except:
            self.use_fallback = True
            self.buffer.append(pcm_float32.copy())

    async def finalize(self) -> str:
        """Call REST API if fallback active, else close WebSocket gracefully."""
        if self.use_fallback:
            if not self.buffer:
                return ""
            
            print(f"PIPELINE -> Finalizing via REST REST Fallback ({len(self.buffer)} chunks)...")
            # Combine buffer
            full_audio = np.concatenate(self.buffer)
            
            # Apply high-quality noise reduction to the whole capture
            from audio.audio_utils import reduce_noise
            full_audio = reduce_noise(full_audio, sample_rate=SAMPLE_RATE)
            
            # Use the existing speech_to_text REST implementation
            from .sarvam_stt import speech_to_text
            # Note: speech_to_text handles numpy arrays
            transcript = speech_to_text(
                full_audio, 
                sample_rate=SAMPLE_RATE, 
                use_vad=False, # VAD already handled
                language_code=self.language_code
            )
            return transcript if transcript else ""

        if self.ws:
            try:
                await self.ws.send(json.dumps({"type": "end"}))
            except:
                pass
        await asyncio.sleep(2.0)
        return self.transcript.strip()

    async def close(self):
        if self._recv_task:
            self._recv_task.cancel()
        if self.ws:
            await self.ws.close()
        self.buffer = []

# Forwarding batch export
try:
    from .sarvam_stt import speech_to_text as speech_to_text_batch
except ImportError:
    speech_to_text_batch = None
