# EchoFind model results

Results of the `simclr-b128` run on FMA-Small, trained on 23 December 2026 with `train_all.ps1`. Weights, the index, and the JSON reports are not stored in Git. They are written to `weights/simclr-b128/` and `results/simclr-b128/`.

## Training

| Setting | Value |
|---|---|
| Model | SimCLR, ResNet-18 encoder, 512-dimensional embeddings |
| Data | 7,994 decodable tracks of 8,000 (7,195 training, 799 validation) |
| Batch | 128 tracks |
| Epochs | 100, exported from epoch 98 |
| Validation loss | 2.827 after epoch 1, 0.046 at epoch 98 |
| Hardware and epoch time | RTX 5050 Laptop GPU, 2.6 hours in total |

## Catalog retrieval

`benchmark_retrieval.py --samples 500` searches all 7,994 indexed tracks with random excerpts mixed with white noise.

| SNR | Clip | Recall@1 | Recall@5 |
|---|---|---|---|
| 20 dB | 5 s | 99.0% | 99.8% |
| 20 dB | 2 s | 90.8% | 98.2% |
| 10 dB | 5 s | 98.0% | 99.8% |
| 10 dB | 2 s | 84.4% | 96.4% |
| 5 dB | 5 s | 93.4% | 98.8% |
| 5 dB | 2 s | 74.8% | 92.4% |
| 0 dB | 5 s | 77.6% | 94.0% |
| 0 dB | 2 s | 52.4% | 78.2% |

Most benchmark tracks were also used for training. A separate one-off check compared Recall@1 on the validation tracks, which the encoder was not trained on, with a random sample of training tracks. Validation loss on those tracks selected the exported epoch.

| SNR | Clip | Validation tracks (799) | Training tracks (798) |
|---|---|---|---|
| 20 dB | 5 s | 98.5% | 99.4% |
| 20 dB | 2 s | 92.1% | 89.7% |
| 5 dB | 5 s | 91.2% | 94.1% |
| 5 dB | 2 s | 74.1% | 77.6% |
| 0 dB | 5 s | 74.6% | 77.7% |

## Genre linear probe

With 10% of the labels, a linear classifier on frozen embeddings reaches a weighted F1 of 0.448 and 46% accuracy on the other 7,195 tracks. Chance is 12.5% for the eight balanced genres.

## Limits

- All noise was synthetic. Recordings made with a phone in a real room have not been tested.
- Two-second clips are much less reliable in heavy noise.
- The embeddings suit track identification better than genre classification.
