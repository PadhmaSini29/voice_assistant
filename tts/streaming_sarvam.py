"""
Streaming TTS via Sarvam AI WebSocket API
With automatic fallback to REST if WebSocket fails.
"""

import asyncio
import json
import base64
import os
import websockets
import requests
import numpy as np
from dotenv import load_dotenv

load_dotenv()

API_KEY     = os.getenv("SARVAM_API_KEY")
WS_URL      = "wss://api.sarvam.ai/text-to-speech/ws"
REST_URL    = "https://api.sarvam.ai/text-to-speech"

class StreamingSarvamTTS:
    def __init__(self, speaker: str = "aditya", 
                 language_code: str = "hi-IN",
                 model: str = "bulbul:v3",
                 player = None):
        self.speaker       = speaker
        self.language_code = language_code
        self.model_name    = model
        self.player        = player
        self.ws            = None
        self._recv         = None
        self.use_fallback  = False
        self.sample_rate   = 16000 if "v3" in model else 8000

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def connect(self):
        if not API_KEY: 
            self.use_fallback = True
            return
        
        headers = {"api-subscription-key": str(API_KEY)}
        
        try:
            self.ws = await websockets.connect(
                WS_URL,
                additional_headers=headers,
                ping_interval=20,
            )
            
            # Revised config frame (Handshake)
            config = {
                "type": "config",
                "data": {
                    "speaker": self.speaker,
                    "sampling_rate": self.sample_rate,
                    "language_code": self.language_code,
                    "model": self.model_name
                }
            }
            print(f"PIPELINE -> Sending TTS Config: {config}")
            await self.ws.send(json.dumps(config))
            self._recv = asyncio.create_task(self._receive_loop())
            print("PIPELINE -> TTS Handshake Sent.")
        except Exception as e:
            print(f"PIPELINE -> TTS WebSocket Failed: {e}. Using REST Fallback.")
            self.use_fallback = True
            self.ws = None

    async def _receive_loop(self):
        print("PIPELINE -> TTS Receiver loop active.")
        try:
            async for msg in self.ws:
                if isinstance(msg, bytes):
                    print(f"PIPELINE -> Received binary chunk: {len(msg)} bytes")
                    if self.player:
                        self.player.push_audio(msg)
                else:
                    try:
                        data = json.loads(msg)
                        # Check for base64 audio in JSON
                        if "audio" in data:
                            print(f"PIPELINE -> Received JSON base64 chunk: {len(data['audio'])} chars")
                            audio_bytes = base64.b64decode(data["audio"])
                            if self.player:
                                self.player.push_audio(audio_bytes)
                        
                        if "error" in data:
                            print(f"PIPELINE -> TTS Server Error: {data}")
                        
                        # Sometimes servers send periodic info messages
                        # print(f"PIPELINE -> Received JSON msg: {msg[:100]}")
                    except Exception as e:
                        print(f"PIPELINE -> Received non-JSON text: {msg[:50]}... Error: {e}")
        except Exception as e:
            print(f"PIPELINE -> TTS Receive Loop Terminal Error: {e}")

    async def send_text(self, text: str):
        """Streaming send (WebSocket) or Batch send (REST Fallback)."""
        if not text.strip(): return
        
        if self.use_fallback:
            try:
                from .sarvam_tts import text_to_speech
                # Request TTS from REST API
                audio_any = text_to_speech(
                    text, 
                    target_language_code=self.language_code,
                    speaker=self.speaker,
                    model=self.model_name
                )
                if audio_any and self.player:
                    import io
                    import scipy.io.wavfile as wavfile
                    # Wrap bytes in IO buffer and decode WAV
                    try:
                        fs, data = wavfile.read(io.BytesIO(audio_any))
                        # Convert to int16 PCM if not already
                        if data.dtype != np.int16:
                            data = (data * 32767).astype(np.int16)
                        self.player.push_audio(data.tobytes())
                    except:
                        # Fallback for non-wav (like mp3) - push raw if all fails
                        self.player.push_audio(audio_any)
            except Exception as e:
                print(f"PIPELINE -> TTS Fallback Failed: {e}")
            return

        if self.ws:
            try:
                msg = {
                    "type": "text",
                    "data": {
                        "text": text
                    }
                }
                # print(f"DEBUG: Sending TTS Text: {text}")
                await self.ws.send(json.dumps(msg))
            except Exception as e:
                print(f"PIPELINE -> TTS Send Error: {e}")
                self.use_fallback = True

    async def finalize(self):
        if self.ws:
            try:
                await self.ws.send(json.dumps({"text": ""})) 
            except:
                pass
        await asyncio.sleep(1.0)
        if self.player:
            self.player.done()

    async def close(self):
        if self._recv:
            self._recv.cancel()
        if self.ws:
            await self.ws.close()
