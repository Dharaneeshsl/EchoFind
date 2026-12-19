"""Public audio embedding and track identification interface."""
from os.path import join
from typing import Dict

import numpy as np
import torch

import config
from audio_processing import clip_spectrogram, load_audio
from model import ResNetEncoder

DEFAULT_ENCODER_PATH = join(config.WEIGHTS_DIR, "encoder.pth")


class AudioEncoder:
    def __init__(self, encoder_path=DEFAULT_ENCODER_PATH, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            checkpoint = torch.load(encoder_path, map_location="cpu", weights_only=True)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Trained encoder missing at {encoder_path}. Run python start_training.py or provide a checkpoint."
            ) from error
        self.encoder = ResNetEncoder(embedding_dim=config.EMBEDDING_DIM)
        self.encoder.load_state_dict(checkpoint.get("encoder_state_dict", checkpoint))
        self.encoder.to(self.device).eval()

    @torch.inference_mode()
    def embed_batch(self, spectrograms):
        return np.concatenate([
            self.encoder(batch.to(self.device)).cpu().numpy()
            for batch in spectrograms.split(config.BATCH_SIZE)
        ])

    def get_embedding(self, audio_path):
        spectrogram = clip_spectrogram(load_audio(audio_path))
        return self.embed_batch(spectrogram.unsqueeze(0))[0]


_DEFAULT_ENCODER = None
_DEFAULT_ENCODER_KEY = None


def get_default_encoder(encoder_path=DEFAULT_ENCODER_PATH) -> AudioEncoder:
    """Reuse the encoder until the checkpoint changes."""
    from pathlib import Path

    global _DEFAULT_ENCODER, _DEFAULT_ENCODER_KEY
    path = Path(encoder_path).resolve()
    if not path.is_file():
        return AudioEncoder(path)
    stat = path.stat()
    key = (path, stat.st_mtime_ns, stat.st_size)
    if _DEFAULT_ENCODER_KEY != key:
        _DEFAULT_ENCODER = AudioEncoder(path)
        _DEFAULT_ENCODER_KEY = key
    return _DEFAULT_ENCODER


def get_embedding(audio_path, encoder_path=DEFAULT_ENCODER_PATH) -> np.ndarray:
    return get_default_encoder(encoder_path).get_embedding(audio_path)


def predict_track(noisy_audio_path, database: Dict[str, np.ndarray], encoder_path=DEFAULT_ENCODER_PATH) -> str:
    if not database:
        raise ValueError("The track catalog is empty.")
    query = get_embedding(noisy_audio_path, encoder_path)
    return max(database, key=lambda track: float(np.max(database[track] @ query)))
