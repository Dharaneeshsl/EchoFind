"""
Comprehensive Pytest test suite for EchoFind.
Tests model shapes, contrastive loss, augmentation safety, label loading, and retrieval fallbacks.
"""
import os
import sys
import numpy as np
import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from audio_processing import audio_to_logmel, normalize_spectrogram
from augmentations import TimeMasking, FrequencyMasking, AudioAugmentationPipeline
from model import ResNetEncoder, SimCLRModel
from loss import NTXentLoss
from evaluate import load_fma_labels
from retrieval import AudioRetrievalSystem
import submission


def test_spectrogram_conversion_shape():
    """Verify spectrogram conversion produces expected dimensions."""
    dummy_waveform = torch.randn(1, 22050 * 5)  # 5 seconds at 22,050 Hz
    spec = audio_to_logmel(dummy_waveform)
    spec_norm = normalize_spectrogram(spec)
    assert spec_norm.dim() == 3
    assert spec_norm.shape[0] == 1
    assert spec_norm.shape[1] == config.N_MELS
    assert spec_norm.shape[2] > 0


def test_resnet_encoder_normalization():
    """Verify encoder outputs unit-normalized vectors of configured dimension."""
    encoder = ResNetEncoder(embedding_dim=config.EMBEDDING_DIM)
    encoder.eval()
    dummy_input = torch.randn(4, 1, config.N_MELS, 215)
    with torch.no_grad():
        embeddings = encoder(dummy_input)

    assert embeddings.shape == (4, config.EMBEDDING_DIM)
    norms = torch.norm(embeddings, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_simclr_model_projection():
    """Verify projection head outputs correct projection dimensionality."""
    model = SimCLRModel(embedding_dim=config.EMBEDDING_DIM, projection_dim=config.PROJECTION_DIM)
    model.eval()
    dummy_input = torch.randn(2, 1, config.N_MELS, 215)
    with torch.no_grad():
        projections = model(dummy_input)

    assert projections.shape == (2, config.PROJECTION_DIM)


def test_nt_xent_loss_positive():
    """Verify NT-Xent loss computes non-negative float scalar for positive pairs."""
    loss_fn = NTXentLoss(temperature=config.TEMPERATURE)
    z1 = torch.nn.functional.normalize(torch.randn(4, config.PROJECTION_DIM), p=2, dim=1)
    z2 = torch.nn.functional.normalize(torch.randn(4, config.PROJECTION_DIM), p=2, dim=1)
    
    loss = loss_fn(z1, z2)
    assert isinstance(loss.item(), float)
    assert loss.item() > 0.0


def test_augmentation_short_clip_bounds():
    """Verify TimeMasking and FrequencyMasking do not throw ValueError on short clips."""
    time_mask = TimeMasking(time_mask_param=30, num_masks=2)
    freq_mask = FrequencyMasking(freq_mask_param=25, num_masks=2)

    # Extremely short clip: 5 time frames, 10 mels
    short_spec = torch.randn(1, 10, 5)
    
    masked_time = time_mask(short_spec)
    masked_freq = freq_mask(short_spec)

    assert masked_time.shape == short_spec.shape
    assert masked_freq.shape == short_spec.shape


def test_load_fma_labels_zero_padded_keys(tmp_path):
    """Verify load_fma_labels correctly indexes zero-padded 6-digit FMA filenames."""
    data_dir = tmp_path / "fma_test"
    data_dir.mkdir()

    # Create dummy tracks.csv with FMA structure
    csv_content = (
        ",track,track\n"
        ",title,genre_top\n"
        "track_id,,\n"
        "2,dummy,Rock\n"
        "134,dummy,Hip-Hop\n"
    )
    tracks_csv = data_dir / "tracks.csv"
    tracks_csv.write_text(csv_content)

    labels = load_fma_labels(str(data_dir))
    assert "000002.mp3" in labels
    assert "000134.mp3" in labels
    assert labels["000002.mp3"] != labels["000134.mp3"]


@pytest.fixture
def encoder_checkpoint(tmp_path):
    checkpoint = tmp_path / "encoder.pth"
    torch.save(ResNetEncoder().state_dict(), checkpoint)
    return checkpoint


def test_retrieval_system_search_modes(tmp_path, encoder_checkpoint):
    """Verify AudioRetrievalSystem operates correctly under both FAISS and brute-force modes."""
    import soundfile as sf
    
    retrieval = AudioRetrievalSystem(encoder_checkpoint, device='cpu')
    dim = config.EMBEDDING_DIM
    v1 = np.random.randn(dim).astype(np.float32)
    v1 /= np.linalg.norm(v1)
    
    retrieval.database = {"000001.mp3": v1}
    retrieval.track_ids = ["000001.mp3"]

    # Create dummy audio query file
    audio_path = str(tmp_path / "query.wav")
    dummy_wav = np.random.randn(22050 * 2).astype(np.float32)
    sf.write(audio_path, dummy_wav, 22050)

    # Test brute-force search mode (faiss_index = None)
    retrieval.faiss_index = None
    results_brute = retrieval.predict_track(audio_path, top_k=1)
    assert len(results_brute) == 1
    assert results_brute[0][0] == "000001.mp3"

    # Test FAISS index rebuild and load_index end-to-end
    save_path = str(tmp_path / "tmp_test_idx.pkl")
    retrieval.save_index(save_path)
    retrieval.load_index(save_path)
    
    results_loaded = retrieval.predict_track(audio_path, top_k=5)
    assert len(results_loaded) == 1
    assert results_loaded[0][0] == "000001.mp3"


def test_audio_and_weights_are_required(tmp_path):
    from audio_processing import load_audio

    with pytest.raises(FileNotFoundError, match="Trained encoder missing"):
        AudioRetrievalSystem(tmp_path / "missing.pth")
    invalid_audio = tmp_path / "invalid.wav"
    invalid_audio.write_bytes(b"this is not an audio file")
    with pytest.raises(ValueError, match="Could not decode"):
        load_audio(invalid_audio)
    with pytest.raises(FileNotFoundError, match="tracks.csv"):
        load_fma_labels(str(tmp_path))


def test_submission_caching(encoder_checkpoint):
    """Verify submission module reuses encoder instance across calls."""
    enc1 = submission.get_default_encoder(encoder_checkpoint)
    enc2 = submission.get_default_encoder(encoder_checkpoint)
    assert enc1 is enc2


def test_mix_noise_hits_requested_snr():
    from augmentations import mix_noise

    clean = torch.sin(torch.arange(22050) * 0.1).unsqueeze(0)
    for color in (0.0, 1.0, 2.0):
        noise = mix_noise(clean, 5.0, color) - clean
        snr = 10 * torch.log10(clean.square().mean() / noise.square().mean())
        assert abs(snr.item() - 5.0) < 0.1
    silence = torch.zeros(1, 22050)
    assert torch.equal(mix_noise(silence, 5.0), silence)


def test_dataset_views_are_noisy_and_fixed_size(tmp_path):
    import soundfile as sf
    from audio_processing import CLIP_FRAMES
    from dataset import ContrastiveAudioDataset

    sf.write(tmp_path / "track.wav", np.random.default_rng(0).normal(0, 0.1, 22050 * 8), 22050)
    training = ContrastiveAudioDataset(tmp_path)
    for _ in range(20):
        for view in training[0]:
            assert view.shape == (1, config.N_MELS, CLIP_FRAMES)
            assert torch.isfinite(view).all()
    validation = ContrastiveAudioDataset(tmp_path, augment=False, deterministic=True)
    first, second = validation[0], validation[0]
    assert all(torch.equal(a, b) for a, b in zip(first, second))
