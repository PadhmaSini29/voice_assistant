"""
Streaming TTS Player
Supports real-time audio playback through sounddevice OutputStream.
"""

import threading
import queue
import numpy as np
import sounddevice as sd
import time

class WordSyncPlayer:
    """
    Plays audio chunks as they arrive using a non-blocking OutputStream.
    Correctly handles residue buffers to prevent audio loss.
    """

    def __init__(self, on_word=None, on_done=None, sample_rate=24000):
        self.on_word     = on_word
        self.on_done     = on_done
        self.sample_rate = sample_rate
        self._stop       = threading.Event()
        self._audio_q    = queue.Queue()
        self._word_q     = queue.Queue()
        self._thread     = None
        self._stream     = None
        self._is_playing = False
        self._residue    = np.array([], dtype=np.float32)

    def start(self):
        self._stop.clear()
        self._is_playing = True
        self._residue = np.array([], dtype=np.float32)
        
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                callback=self._callback
            )
            self._stream.start()
            print(f"PIPELINE -> Audio Output Session Started ({self.sample_rate}Hz)")
        except Exception as e:
            print(f"PIPELINE -> CRITICAL Error starting audio device: {e}")
            self._is_playing = False

        self._thread = threading.Thread(target=self._word_worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._is_playing = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def push_audio(self, chunk_bytes: bytes):
        if self._is_playing:
            self._audio_q.put(chunk_bytes)

    def push_words(self, words: list):
        for w in words:
            self._word_q.put(w)

    def done(self):
        self._audio_q.put(None)

    def _callback(self, outdata, frames, time_info, status):
        filled = 0
        outdata.fill(0)
        
        # 1. Use residue first
        if len(self._residue) > 0:
            take = min(len(self._residue), frames)
            outdata[:take, 0] = self._residue[:take]
            self._residue = self._residue[take:]
            filled = take
            
        # 2. Pull from queue
        while filled < frames and not self._stop.is_set():
            try:
                chunk_bytes = self._audio_q.get_nowait()
                if chunk_bytes is None:
                    self._is_playing = False
                    if filled == 0 and self.on_done:
                        threading.Thread(target=self.on_done).start()
                    break
                
                # Convert
                arr = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                
                # Feedback on first chunk
                if filled == 0 and len(arr) > 0:
                     # print(f"DEBUG: Playing audio slice ({len(arr)} samples)")
                     pass

                # Fill
                needed = frames - filled
                take = min(len(arr), needed)
                outdata[filled:filled+take, 0] = arr[:take]
                
                # Store residue
                if len(arr) > take:
                    self._residue = arr[take:]
                
                filled += take
                
            except queue.Empty:
                break

    def _word_worker(self):
        start_time = time.monotonic()
        while not self._stop.is_set():
            try:
                w = self._word_q.get(timeout=0.2)
                elapsed = time.monotonic() - start_time
                wait = w['start'] - elapsed
                if wait > 0:
                    time.sleep(wait)
                if not self._stop.is_set() and self.on_word:
                    self.on_word(w['word'], w['start'], w['end'])
            except queue.Empty:
                continue
            except Exception:
                break
