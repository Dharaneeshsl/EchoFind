"""Search a catalog of real recordings using trained EchoFind embeddings."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import pickle
from pathlib import Path
import tempfile

import numpy as np
import torch

import config
from audio_processing import CLIP_SAMPLES, clip_spectrogram, find_audio_files, load_audio
from submission import AudioEncoder

try:
    import faiss
except ImportError:
    faiss = None


def catalog_windows(path):
    """Return spectrograms of overlapping five-second windows, or None if unreadable."""
    try:
        waveform = load_audio(path)
    except ValueError as error:
        print(f"Skipping {path}: {error}", flush=True)
        return None
    last_start = max(0, waveform.shape[-1] - CLIP_SAMPLES)
    windows = list(range(0, last_start + 1, CLIP_SAMPLES // 2))
    if windows[-1] != last_start:
        windows.append(last_start)
    return torch.stack([clip_spectrogram(waveform, offset) for offset in windows])


class AudioRetrievalSystem:
    def __init__(
        self, encoder_path=os.path.join(config.WEIGHTS_DIR, "encoder.pth"),
        device=None,
    ):
        self.audio_encoder = AudioEncoder(encoder_path, device)
        self.encoder = self.audio_encoder.encoder
        self.device = self.audio_encoder.device
        with open(encoder_path, "rb") as weights:
            self.encoder_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
        self.database = {}
        self.track_ids = []
        self.faiss_index = None

    def build_index(self, data_dir=config.DATA_DIR, use_faiss=True, *, max_tracks=None):
        files = find_audio_files(data_dir)
        if max_tracks is not None:
            files = files[:max_tracks]
        database = {}
        with ThreadPoolExecutor(max(1, config.NUM_WORKERS)) as pool:
            # Decode in groups so spectrograms waiting for the encoder stay bounded in memory.
            for start in range(0, len(files), 64):
                group = files[start:start + 64]
                for path, windows in zip(group, pool.map(catalog_windows, group)):
                    if windows is not None:
                        database[path.relative_to(data_dir).as_posix()] = self.audio_encoder.embed_batch(windows)
        if not database:
            raise ValueError(f"No decodable tracks found in {data_dir}.")
        self.database = database
        self._rebuild_search(use_faiss)

    def _rebuild_search(self, use_faiss=True):
        self.track_ids = []
        self.faiss_index = None
        vectors = []
        for track_id, embedding in self.database.items():
            windows = np.atleast_2d(embedding).astype(np.float32)
            self.track_ids.extend([track_id] * len(windows))
            vectors.append(windows)
        if faiss is not None and use_faiss and vectors:
            matrix = np.concatenate(vectors)
            self.faiss_index = faiss.IndexFlatIP(matrix.shape[1])
            self.faiss_index.add(matrix)

    def predict_track(self, noisy_audio_path, top_k=1):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if not self.database:
            raise ValueError("Build or load a retrieval index before searching.")
        query = self.audio_encoder.get_embedding(noisy_audio_path)
        if self.faiss_index is None:
            scores = [
                (track_id, float(np.max(embedding @ query)))
                for track_id, embedding in self.database.items()
            ]
            return sorted(scores, key=lambda item: (-item[1], item[0]))[:top_k]

        # Search enough windows to return distinct tracks, even when one track repeats.
        count = min(top_k, self.faiss_index.ntotal)
        while True:
            scores, indices = self.faiss_index.search(query.reshape(1, -1), count)
            matches = {}
            for score, index in zip(scores[0], indices[0]):
                matches.setdefault(self.track_ids[index], float(score))
            if len(matches) >= top_k or count == self.faiss_index.ntotal:
                return list(matches.items())[:top_k]
            count = min(count * 2, self.faiss_index.ntotal)

    def save_index(self, index_path):
        """Save a local index atomically."""
        path = Path(index_path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
            temporary = Path(target.name)
            try:
                pickle.dump({"database": self.database, "encoder_sha256": self.encoder_sha256}, target)
            except BaseException:
                target.close()
                temporary.unlink()
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def load_index(self, index_path):
        """Load an index created locally by build_index.py."""
        with open(index_path, "rb") as source:
            index = pickle.load(source)
        digest = index.get("encoder_sha256")
        if digest is not None and digest != self.encoder_sha256:
            raise ValueError("The index belongs to a different encoder. Rebuild it with python build_index.py.")
        self.database = index["database"]
        self._rebuild_search()
