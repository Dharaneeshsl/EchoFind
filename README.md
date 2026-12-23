# EchoFind

EchoFind trains a SimCLR ResNet-18 encoder for music clip retrieval. It embeds overlapping windows of catalog recordings and ranks distinct tracks by cosine similarity to a query. The Streamlit app accepts an uploaded clip or generates a noisy query from a catalog track.

## Set up

Use Python 3.11. For GPU training, install matching CUDA-enabled PyTorch, TorchVision, and TorchAudio wheels before installing the remaining dependencies.

```bash
python -m venv .venv
# Activate the environment for your shell
python -m pip install -r requirements.txt pytest
python -m pytest tests/
```

Fetch and verify the original [FMA-Small audio and metadata](https://github.com/mdeff/fma#data).

```bash
python prepare_fma.py
```

If you already have the two official ZIPs, use `python prepare_fma.py --archives <folder> --offline`. When the audio ZIP is stored separately, pass it with `--audio-archive <path>`. Re-running preparation after an interruption verifies and reuses the tracks already extracted. The default output is `data/fma_small/` and `data/fma_metadata/tracks.csv`. You can point EchoFind to existing files using `ECHOFIND_DATA_DIR`, `ECHOFIND_WEIGHTS_DIR`, and `ECHOFIND_RESULTS_DIR`.

## Train and index

Check the selected device, catalog split, and checkpoint compatibility before training. The check runs forward passes on real audio and leaves checkpoints untouched. Pass the same settings and environment variables you plan to use for training.

```bash
python start_training.py --require-cuda --check-only
```

```bash
python start_training.py --require-cuda
python build_index.py
python benchmark_retrieval.py --samples 50
python evaluate.py
python -m streamlit run app.py
```

On Windows, `powershell -ExecutionPolicy Bypass -File train_all.ps1` runs training, indexing, the benchmark, and the genre probe in one resumable command. Pass `-RunName <name>` to start a separate run. Add `-CheckOnly` for the preflight.

The training default is 100 epochs with early stopping on validation loss. Each completed epoch reports its elapsed time and the estimated time to the configured epoch limit. By default, checkpoints go to `weights/simclr-b128/` and reports to `results/simclr-b128/`. Re-running the same command resumes from `last_model.pth`. The best validation checkpoint is saved to `best_model.pth`, and training exports `encoder.pth` for inference. Use a new weights directory to start a separate training run. The retrieval index is tied to the exported encoder and should be rebuilt when weights change.

Benchmark Recall@1 and Recall@5 describe identification among the indexed tracks using noisy excerpts. See [RESULTS.md](RESULTS.md) for the measured results.

If the default CUDA run fails during backpropagation, try `python start_training.py --require-cuda --batch-size 16 --accumulation-steps 8 --no-cudnn --no-amp`, which keeps 128 tracks in each contrastive batch. Set a new weights directory if resuming with different training settings.
