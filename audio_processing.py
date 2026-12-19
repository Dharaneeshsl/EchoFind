"""Decode real audio and prepare fixed-length log-mel inputs."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

import config

AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".ogg", ".m4a")
CLIP_SAMPLES = 5 * config.SAMPLE_RATE
CLIP_FRAMES = CLIP_SAMPLES // config.HOP_LENGTH + 1


def find_audio_files(data_dir):
    return sorted(
        path for path in Path(data_dir).rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


@lru_cache(maxsize=16)
def resampler(source_rate, target_rate):
    return torchaudio.transforms.Resample(source_rate, target_rate)


def load_audio(file_path, target_sr=config.SAMPLE_RATE, *, offset=0, duration=None):
    """Return mono float32 audio from a path or uploaded file, with bounds in seconds."""
    try:
        source = str(file_path) if isinstance(file_path, Path) else file_path
        with sf.SoundFile(source) as audio:
            sr = audio.samplerate
            if offset:
                audio.seek(round(offset * sr))
            frames = -1 if duration is None else round(duration * sr)
            samples = audio.read(frames=frames, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
        if sr != target_sr:
            waveform = resampler(sr, target_sr)(waveform)
    except (OSError, ValueError, RuntimeError) as error:
        if not isinstance(file_path, (str, Path)):
            raise ValueError("Could not decode uploaded audio.") from error
        try:
            import librosa

            samples, _ = librosa.load(str(file_path), sr=target_sr, mono=True, offset=offset, duration=duration)
            waveform = torch.from_numpy(samples).unsqueeze(0)
        except Exception as fallback_error:
            raise ValueError(f"Could not decode audio at {file_path}") from fallback_error

    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f"Audio is empty or contains invalid samples: {file_path}")
    return waveform


@lru_cache(maxsize=16)
def mel_transform(sample_rate, n_mels, n_fft, hop_length, fmax):
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, f_max=fmax, norm="slaney", mel_scale="slaney",
    )


def audio_to_logmel(
    waveform, sample_rate=config.SAMPLE_RATE, n_mels=config.N_MELS,
    n_fft=config.N_FFT, hop_length=config.HOP_LENGTH, fmax=config.FMAX,
):
    minimum = n_fft // 2 + 1
    if waveform.shape[-1] < minimum:
        waveform = F.pad(waveform, (0, minimum - waveform.shape[-1]))
    transform = mel_transform(sample_rate, n_mels, n_fft, hop_length, fmax)
    return (transform(waveform) + 1e-8).log()


def normalize_spectrogram(spectrogram):
    std = spectrogram.std(unbiased=False)
    return (spectrogram - spectrogram.mean()) / std.clamp_min(1e-8)


def preprocess_audio(file_path, normalize=True):
    logmel = audio_to_logmel(load_audio(file_path))
    return normalize_spectrogram(logmel) if normalize else logmel


def clip_spectrogram(waveform, start=None):
    """Encode a five-second window, centered by default, and pad short clips."""
    if start is None:
        start = max(0, (waveform.shape[-1] - CLIP_SAMPLES) // 2)
    clip = waveform[..., start:start + CLIP_SAMPLES]
    spectrogram = normalize_spectrogram(audio_to_logmel(clip))
    return F.pad(spectrogram, (0, CLIP_FRAMES - spectrogram.shape[-1]))


def add_noise(audio: np.ndarray, noise_std: float = 0.01) -> np.ndarray:
    """Add Gaussian noise to an audio array for the interactive demo."""
    return np.clip(audio + np.random.normal(0, noise_std, audio.shape), -1.0, 1.0)
