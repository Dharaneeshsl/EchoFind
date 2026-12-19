"""Measure catalog retrieval on random excerpts with signal-relative noise."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import soundfile as sf

import config
from audio_processing import load_audio
from retrieval import AudioRetrievalSystem


def run_retrieval_benchmark(num_samples=50):
    if num_samples < 1:
        raise ValueError("The benchmark requires at least one query.")
    system = AudioRetrievalSystem()
    system.load_index(Path(config.RESULTS_DIR) / "retrieval_index.pkl")
    rng = np.random.default_rng(config.RANDOM_SEED)
    tracks = sorted(system.database)
    sampled = rng.choice(tracks, size=min(num_samples, len(tracks)), replace=False)
    queries = []
    for track in sampled:
        waveform = load_audio(Path(config.DATA_DIR) / track)[0].numpy()
        start = int(rng.integers(max(1, len(waveform) - 5 * config.SAMPLE_RATE + 1)))
        queries.append((track, waveform[start:]))

    report = {"catalog_size": len(tracks), "seed": config.RANDOM_SEED, "conditions": []}
    for snr_db in (20, 10, 5, 0):
        for clip_seconds in (2, 5):
            top1 = top5 = total = 0
            for track, waveform in queries:
                clip = waveform[:clip_seconds * config.SAMPLE_RATE]
                signal_rms = np.sqrt(np.mean(clip ** 2))
                if signal_rms <= 1e-8:
                    continue
                noise = rng.standard_normal(clip.shape)
                noise *= signal_rms * 10 ** (-snr_db / 20) / np.sqrt(np.mean(noise ** 2))
                query = BytesIO()
                sf.write(query, clip + noise, config.SAMPLE_RATE, format="WAV", subtype="FLOAT")
                query.seek(0)
                matches = [result[0] for result in system.predict_track(query, top_k=5)]
                top1 += matches[0] == track
                top5 += track in matches
                total += 1
            if total == 0:
                raise ValueError("No non-silent query clips were available.")
            row = {
                "snr_db": snr_db, "clip_seconds": clip_seconds, "queries": total,
                "recall_at_1": top1 / total, "recall_at_5": top5 / total,
            }
            report["conditions"].append(row)
            print(row, flush=True)
    output = Path(config.RESULTS_DIR) / "retrieval_benchmark.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=50)
    run_retrieval_benchmark(parser.parse_args().samples)
