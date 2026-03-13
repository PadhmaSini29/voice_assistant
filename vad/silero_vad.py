import torch
import numpy as np

model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad'
)

(get_speech_timestamps,
 save_audio,
 read_audio,
 VADIterator,
 collect_chunks) = utils


def detect_speech(audio, sample_rate=16000):
    speech = get_speech_segments(audio, sample_rate)
    return len(speech) > 0


def get_speech_segments(audio, sample_rate=16000):
    """
    Detects speech segments and returns a list of dictionaries with 'start' and 'end' in samples.
    """
    if isinstance(audio, np.ndarray):
        audio_tensor = torch.from_numpy(audio)
    else:
        # Handle cases where audio is a list or other tensor-like
        audio_tensor = torch.tensor(audio)

    # Ensure float32 (Silero VAD expects float32/float64, typically normalized to [-1, 1])
    if audio_tensor.dtype != torch.float32:
        audio_tensor = audio_tensor.to(torch.float32)
        # If it was int16, normalize it
        if audio_tensor.abs().max() > 1.0:
            audio_tensor = audio_tensor / 32768.0

    speech = get_speech_timestamps(
        audio_tensor,
        model,
        sampling_rate=sample_rate
    )
    return speech


def get_speech_only(audio, sample_rate=16000):
    """
    Returns a numpy array containing only the detected speech segments.
    """
    if isinstance(audio, np.ndarray):
        audio_tensor = torch.from_numpy(audio.copy())
    else:
        audio_tensor = torch.tensor(audio)

    # ensure float32
    if audio_tensor.dtype != torch.float32:
        audio_tensor = audio_tensor.to(torch.float32)
        if audio_tensor.abs().max() > 1.0:
            audio_tensor = audio_tensor / 32768.0

    segments = get_speech_timestamps(audio_tensor, model, sampling_rate=sample_rate)
    
    if not segments:
        return np.array([], dtype=np.float32)
        
    speech_tensor = collect_chunks(segments, audio_tensor)
    return speech_tensor.numpy()