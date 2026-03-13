"""
Silero VAD – Streaming Voice Activity Detection
Processes audio in real-time chunks and returns speech segments.
"""

import torch
import numpy as np
import collections

# Load model once at module level
model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False,
    verbose=False
)

(get_speech_timestamps,
 save_audio,
 read_audio,
 VADIterator,
 collect_chunks) = utils

SAMPLE_RATE = 16000
CHUNK_SIZE  = 512   

class StreamingVAD:
    """
    Wraps Silero VADIterator for real-time frame-by-frame detection.

    Usage:
        vad = StreamingVAD()
        for chunk in mic_stream:
            result = vad.process(chunk)
            if result:
                if 'start' in result:  print("Speech started")
                if 'end'   in result:  print("Speech ended")
        vad.reset()
    """

    def __init__(self, threshold: float = 0.5,
                 min_silence_ms: int = 500,
                 speech_pad_ms: int = 100):
        self.threshold       = threshold
        self.min_silence_ms  = min_silence_ms
        self.speech_pad_ms   = speech_pad_ms
        self._iterator       = VADIterator(
            model,
            threshold        = threshold,
            sampling_rate    = SAMPLE_RATE,
            min_silence_duration_ms = min_silence_ms,
            speech_pad_ms    = speech_pad_ms,
        )

    def process(self, chunk: np.ndarray):
        """
        Feed one chunk (numpy float32, shape (CHUNK_SIZE,)) to the VAD.
        Returns a dict with 'start' or 'end' keys when boundaries detected,
        otherwise returns None.
        """
        tensor = torch.from_numpy(chunk.astype(np.float32))
        result = self._iterator(tensor, return_seconds=True)
        return result  # {'start': x} | {'end': x} | None

    def reset(self):
        self._iterator.reset_states()


def has_speech(audio_np: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bool:
    """
    Batch version – used by the old pipeline for compatibility.
    Returns True if any speech is detected in the full audio array.
    """
    tensor    = torch.from_numpy(audio_np.astype(np.float32))
    timestamps = get_speech_timestamps(tensor, model, sampling_rate=sample_rate)
    return len(timestamps) > 0
