"""
Audio Processing Utilities
Includes noise reduction and normalization.
"""

import numpy as np
try:
    import noisereduce as nr
    NR_AVAILABLE = True
except ImportError:
    NR_AVAILABLE = False

if NR_AVAILABLE:
    print("✨ Noise Reduction Engine: ACTIVE (noisereduce)")
else:
    print("⚠️ Noise Reduction Engine: DISABLED (noisereduce not found)")


def reduce_noise(audio_np: np.ndarray, sample_rate: int = 16000, prop_decrease: float = 1.0) -> np.ndarray:
    """
    Applies spectral gating to reduce background noise.
    audio_np: float32 array
    """
    if not NR_AVAILABLE or len(audio_np) < 128:
        return audio_np
        
    try:
        # Stationary noise reduction with parameters tuned for small chunks (512 samples)
        # We ensure n_fft and win_length are <= len(audio_np)
        input_len = len(audio_np)
        n_fft = 512 if input_len >= 512 else 128
        win_length = n_fft
        hop_length = n_fft // 4 # ensure hop_length (step) is much smaller than win_length
        
        reduced_audio = nr.reduce_noise(
            y=audio_np, 
            sr=sample_rate, 
            prop_decrease=prop_decrease,
            stationary=True,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_std_thresh_stationary=1.5
        )
        return reduced_audio
    except Exception as e:
        # We don't want to spam errors for every 32ms chunk
        return audio_np

def normalize_audio(audio_np: np.ndarray) -> np.ndarray:
    """
    Normalizes audio to [-1, 1] range.
    """
    max_val = np.max(np.abs(audio_np))
    if max_val > 0:
        return audio_np / max_val
    return audio_np
