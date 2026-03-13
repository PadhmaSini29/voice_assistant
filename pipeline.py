"""
Real-Time Voice Pipeline
========================
Mic → Silero VAD (streaming) → Sarvam STT (WebSocket) → Groq LLM (streaming)
  → Sarvam TTS (streaming) → Speaker

Runs entirely async.
"""

import asyncio
import threading
import time
import numpy as np
import sounddevice as sd

from vad.streaming_vad       import StreamingVAD, CHUNK_SIZE, SAMPLE_RATE
from stt.streaming_stt       import StreamingSTT
from llm.groq_llm            import chat_stream
from tts.streaming_sarvam    import StreamingSarvamTTS
from tts.streaming_tts       import WordSyncPlayer
from audio.audio_utils       import reduce_noise

# ─── Shared state ─────────────────────────────────────────────────────────────

pipeline_state    = "idle"
_interrupt_flag   = threading.Event()
_conversation_history: list = []

MAX_HISTORY = 20

def interrupt():
    _interrupt_flag.set()

def _set_state(new_state: str, on_state=None):
    global pipeline_state
    pipeline_state = new_state
    if on_state:
        on_state(new_state)

# ─── Main async pipeline ──────────────────────────────────────────────────────

async def run_pipeline(
    on_transcript = None,
    on_response   = None,
    on_state      = None,
    speaker       : str = "aditya",
    language_code : str = "hi-IN",
    model         : str = "bulbul:v3",
    tts_engine    : str = "sarvam"
):
    global _conversation_history

    _interrupt_flag.clear()
    _set_state("Listening (Speak now!)", on_state)
    print("--- Starting Pipeline Turn ---")

    # 1. Initialize VAD & STT
    # 0.3 threshold is a balance between sensitivity and noise rejection
    vad         = StreamingVAD(threshold=0.3, min_silence_ms=900)

    recording   = False
    stt_client  = StreamingSTT(language_code=language_code)
    
    try:
        await stt_client.connect()
        print("STT Socket Connected.")
    except Exception as e:
        print(f"STT Connection Error: {e}")
        _set_state("Error: Connection Failed", on_state)
        return

    loop = asyncio.get_running_loop()
    speech_detected_evt = asyncio.Event()
    speech_stopped_evt  = asyncio.Event()

    def audio_callback(indata, frames, time_info, status):
        nonlocal recording
        if status:
            print(f"Mic Status: {status}")
            
        chunk = indata[:, 0].copy()
        
        # Simple gain boost for low-volume mics (4.0x)
        # We avoid per-chunk noise reduction here as it can distort the signal for VAD
        chunk = chunk * 4.0

        
        result = vad.process(chunk)

        if result and "start" in result and not recording:
            print("VAD -> Speech Started")
            recording = True
            loop.call_soon_threadsafe(speech_detected_evt.set)

        if recording:
            # Parallel send to STT
            asyncio.run_coroutine_threadsafe(stt_client.send_chunk(chunk), loop)

        if result and "end" in result and recording:
            print("VAD -> Speech Ended")
            recording = False
            loop.call_soon_threadsafe(speech_stopped_evt.set)

    # Start microphone stream
    stream = sd.InputStream(
        samplerate   = SAMPLE_RATE,
        channels     = 1,
        dtype        = "float32",
        blocksize    = CHUNK_SIZE,
        callback     = audio_callback,
    )

    with stream:
        # Wait for speech to start (max 6s)
        try:
            await asyncio.wait_for(speech_detected_evt.wait(), timeout=6.0)
            
            # Now wait for speech to stop (max 10s recording)
            await asyncio.wait_for(speech_stopped_evt.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            if not recording:
                print("Pipeline -> No speech detected (timeout).")
                _set_state("No speech heard", on_state)
            else:
                print("Pipeline -> Max recording duration reached.")
            
    # 2. Finalize STT
    _set_state("Thinking...", on_state)
    transcript = await stt_client.finalize()
    await stt_client.close()

    if not transcript:
        print("Pipeline -> Empty transcript.")
        _set_state("I couldn't hear that clearly", on_state)
        await asyncio.sleep(1) # let user see message
        return

    print(f"Pipeline -> Transcript: {transcript}")
    if on_transcript:
        on_transcript(transcript)

    _conversation_history.append({"role": "user", "content": transcript})
    if len(_conversation_history) > MAX_HISTORY:
        _conversation_history[:] = _conversation_history[-MAX_HISTORY:]

    # 3. LLM Generation + TTS Streaming
    full_response = ""
    # v3 models use 16kHz. Local F5-TTS uses 24kHz.
    sr = 16000 if tts_engine == "sarvam" else 24000
    
    player = WordSyncPlayer(sample_rate=sr)
    player.start()
    _set_state("Speaking...", on_state)

    if tts_engine == "sarvam":
        try:
            async with StreamingSarvamTTS(player=player, speaker=speaker, language_code=language_code, model=model) as tts:
                for sentence in chat_stream(transcript, history=_conversation_history[:-1]):
                    if _interrupt_flag.is_set():
                        player.stop()
                        break
                    full_response += sentence + " "
                    if on_response:
                        on_response(sentence)
                    await tts.send_text(sentence + " ")
                
                if not _interrupt_flag.is_set():
                    await tts.finalize()
        except Exception as e:
            print(f"TTS Streaming Error: {e}")
            _set_state(f"TTS Error: {e}", on_state)
    else:
        # Local IndicF5 (Non-streaming simulation)
        from tts.indicf5_tts import text_to_speech_local
        for sentence in chat_stream(transcript, history=_conversation_history[:-1]):
            if _interrupt_flag.is_set(): break
            full_response += sentence + " "
            audio_raw, err = text_to_speech_local(sentence)
            if audio_raw is not None:
                pcm_int16 = (audio_raw * 32767).astype(np.int16)
                player.push_audio(pcm_int16.tobytes())
        player.done()

    # Add assistant response to history
    if full_response.strip():
        _conversation_history.append({"role": "assistant", "content": full_response.strip()})

    _set_state("Finished turn", on_state)
    await asyncio.sleep(0.5)

def clear_history():
    global _conversation_history
    _conversation_history.clear()
