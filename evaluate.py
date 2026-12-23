"""
Evaluation script for linear probe and semantic verification.
"""
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from typing import Tuple, Dict, Optional
import config
from model import ResNetEncoder
from audio_processing import clip_spectrogram, find_audio_files, load_audio


class LabeledAudioDataset(Dataset):
    """Dataset for evaluation with labels."""
    
    def __init__(self, audio_files, labels, track_ids):
        self.audio_files = audio_files
        self.labels = labels
        self.track_ids = track_ids
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        audio_path = self.audio_files[idx]
        label = self.labels[idx]
        track_id = self.track_ids[idx]
        
        spectrogram = clip_spectrogram(load_audio(audio_path))
        return spectrogram, label, track_id


def is_readable(path):
    try:
        load_audio(path)
    except ValueError as error:
        print(f"Skipping {path}: {error}")
        return False
    return True


def extract_embeddings(
    encoder: ResNetEncoder,
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract embeddings from dataset.
    
    Returns:
        embeddings, labels, track_ids
    """
    encoder.eval()
    embeddings = []
    labels = []
    track_ids = []
    
    with torch.no_grad():
        for spectrogram, label, track_id in tqdm(dataloader, desc="Extracting embeddings"):
            spectrogram = spectrogram.to(device)
            embedding = encoder(spectrogram)
            embeddings.append(embedding.cpu().numpy())
            labels.extend(label.numpy() if isinstance(label, torch.Tensor) else label)
            track_ids.extend(track_id)
    
    embeddings = np.vstack(embeddings)
    labels = np.array(labels)
    track_ids = np.array(track_ids)
    
    return embeddings, labels, track_ids


def load_fma_labels(data_dir: str = config.DATA_DIR) -> Dict[str, int]:
    """
    Load genre labels from FMA dataset.
    Maps track ID filenames (e.g., '000002.mp3', '000002', '2.mp3') to integer genre class IDs.
    """
    root = Path(data_dir)
    candidates = (root / "tracks.csv", root.parent / "tracks.csv", root.parent / "fma_metadata" / "tracks.csv")
    tracks_csv = next((path for path in candidates if path.is_file()), None)
    if tracks_csv is None:
        raise FileNotFoundError("FMA tracks.csv is required for genre evaluation. See README.md.")

    metadata = pd.read_csv(tracks_csv, index_col=0, header=[0, 1])
    if ("track", "genre_top") not in metadata:
        raise ValueError(f"{tracks_csv} does not contain the FMA track/genre_top column.")
    genres = metadata[("track", "genre_top")].dropna()
    genre_ids = {genre: index for index, genre in enumerate(sorted(genres.unique()))}
    labels = {}
    for track_id, genre in genres.items():
        try:
            track_id = int(track_id)
        except (TypeError, ValueError):
            continue
        for key in (str(track_id), f"{track_id:06d}", f"{track_id}.mp3", f"{track_id:06d}.mp3"):
            labels[key] = genre_ids[genre]
    return labels



def _stratified_split(embeddings, labels, train_ratio):
    if not 0 < train_ratio < 1:
        raise ValueError("The labeled training fraction must be between 0 and 1.")
    rng = np.random.default_rng(config.RANDOM_SEED)
    train_rows, test_rows = [], []
    for label in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == label))
        if len(rows) < 2:
            raise ValueError("Each genre needs at least two labeled samples.")
        count = min(len(rows) - 1, max(1, round(len(rows) * train_ratio)))
        train_rows.extend(rows[:count])
        test_rows.extend(rows[count:])
    return embeddings[train_rows], embeddings[test_rows], labels[train_rows], labels[test_rows]


class TorchLinearProbe:
    """L2-regularized multinomial logistic regression on frozen embeddings."""

    def fit(self, embeddings, labels):
        self.classes_, indices = np.unique(labels, return_inverse=True)
        features = torch.from_numpy(np.ascontiguousarray(embeddings)).double()
        targets = torch.from_numpy(indices)
        self.model = nn.Linear(features.shape[1], len(self.classes_), dtype=torch.float64)
        with torch.no_grad():
            self.model.weight.zero_()
            self.model.bias.zero_()
        optimizer = torch.optim.LBFGS(self.model.parameters(), max_iter=100, line_search_fn="strong_wolfe")

        def objective():
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(self.model(features), targets)
            loss = loss + self.model.weight.square().sum() / (2 * len(features))
            loss.backward()
            return loss

        optimizer.step(objective)
        return self

    @torch.inference_mode()
    def predict(self, embeddings):
        features = torch.from_numpy(np.ascontiguousarray(embeddings)).double()
        return self.classes_[self.model(features).argmax(dim=1).numpy()]


def _classification_summary(labels, predictions):
    classes = sorted(set(labels) | set(predictions))
    report = [f"{'Genre':>8} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}"]
    weighted = 0.0
    for label in classes:
        actual, predicted = labels == label, predictions == label
        true_positives = np.count_nonzero(actual & predicted)
        support = np.count_nonzero(actual)
        precision = true_positives / max(1, np.count_nonzero(predicted))
        recall = true_positives / max(1, support)
        f1 = 2 * true_positives / max(1, support + np.count_nonzero(predicted))
        weighted += f1 * support
        report.append(f"{label:>8} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f} {support:>10}")
    return weighted / len(labels), "\n".join(report)


def linear_probe_evaluation(
    encoder_path: str = os.path.join(config.WEIGHTS_DIR, 'encoder.pth'),
    data_dir: str = config.DATA_DIR,
    train_ratio: float = config.LINEAR_PROBE_TRAIN_RATIO
):
    """
    Evaluate encoder using linear probe on genre classification.
    Uses only train_ratio (default 10%) of labeled data.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score, classification_report
        from sklearn.model_selection import train_test_split
    except ImportError:
        backend = "pytorch"
    else:
        backend = "scikit-learn"

    print("=" * 60)
    print("Linear Probe Evaluation")
    print("=" * 60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load encoder
    encoder = ResNetEncoder(embedding_dim=config.EMBEDDING_DIM).to(device)
    if os.path.exists(encoder_path):
        checkpoint = torch.load(encoder_path, map_location=device, weights_only=True)
        if 'encoder_state_dict' in checkpoint:
            encoder.load_state_dict(checkpoint['encoder_state_dict'])
        else:
            encoder.load_state_dict(checkpoint)
        print(f"Loaded encoder from {encoder_path}")
    else:
        raise FileNotFoundError(f"Encoder not found at {encoder_path}")
    
    encoder.eval()
    
    # Load labels
    print("Loading labels...")
    label_dict = load_fma_labels(data_dir)
    
    audio_files, labels, track_ids = [], [], []
    candidates = [path for path in find_audio_files(data_dir) if path.name in label_dict]
    with ThreadPoolExecutor(max(1, config.NUM_WORKERS)) as pool:
        readable = list(pool.map(is_readable, candidates))
    for path in (path for path, ok in zip(candidates, readable) if ok):
        audio_files.append(path)
        labels.append(label_dict[path.name])
        track_ids.append(path.name)
    if not audio_files:
        raise ValueError(f"No readable audio with FMA genre labels in {data_dir}.")
    print(f"Found {len(audio_files)} labeled audio files")

    # Create dataset
    dataset = LabeledAudioDataset(audio_files, labels, track_ids)
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )
    
    # Extract embeddings
    print("Extracting embeddings...")
    embeddings, labels_array, track_ids_array = extract_embeddings(encoder, dataloader, device)
    
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Labels shape: {labels_array.shape}")
    print(f"Number of classes: {len(np.unique(labels_array))}")
    
    # Split data (10% for training, 90% for testing)
    if backend == "scikit-learn":
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, labels_array, test_size=1.0 - train_ratio,
            stratify=labels_array, random_state=config.RANDOM_SEED,
        )
        linear_probe = LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED)
    else:
        X_train, X_test, y_train, y_test = _stratified_split(embeddings, labels_array, train_ratio)
        linear_probe = TorchLinearProbe()
    
    print(f"Training set: {len(X_train)} samples ({train_ratio*100:.1f}%)")
    print(f"Test set: {len(X_test)} samples ({(1-train_ratio)*100:.1f}%)")
    
    # Train linear probe
    print(f"Training linear probe with {backend}...")
    linear_probe.fit(X_train, y_train)
    y_pred = linear_probe.predict(X_test)
    if backend == "scikit-learn":
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        report_str = classification_report(y_test, y_pred, zero_division=0)
    else:
        f1, report_str = _classification_summary(y_test, y_pred)
    
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"Weighted F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(report_str)
    
    # Save evaluation results to JSON
    eval_json_path = os.path.join(config.RESULTS_DIR, "evaluation_results.json")
    import json
    with open(eval_json_path, "w") as f:
        json.dump({
            "weighted_f1": float(f1),
            "backend": backend,
            "train_ratio": float(train_ratio),
            "num_samples": int(len(embeddings)),
            "num_classes": int(len(np.unique(labels_array)))
        }, f, indent=2)
    print(f"Saved evaluation summary to {eval_json_path}")
    
    return {
        'f1_score': f1,
        'embeddings': embeddings,
        'labels': labels_array,
        'track_ids': track_ids_array,
        'linear_probe': linear_probe
    }


if __name__ == "__main__":
    results = linear_probe_evaluation()
    if results:
        print(f"\nLinear probe F1-score: {results['f1_score']:.4f}")

