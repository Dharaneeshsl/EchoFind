"""Real-audio positive pairs for self-supervised contrastive learning."""
import warnings

import numpy as np
import soundfile as sf
from torch.utils.data import Dataset
from torch.utils.data.dataloader import default_collate

import config
from audio_processing import CLIP_SAMPLES, clip_spectrogram, find_audio_files, load_audio
from augmentations import AudioAugmentationPipeline, PitchShift, TimeStretch, WaveformNoise, mix_noise


class ContrastiveAudioDataset(Dataset):
    def __init__(
        self, data_dir=config.DATA_DIR, augment=True, use_pitch_shift=False,
        use_time_stretch=False, *, deterministic=False,
    ):
        self.audio_files = find_audio_files(data_dir)
        if not self.audio_files:
            raise ValueError(f"No audio files found in {data_dir}. Extract FMA-Small or set ECHOFIND_DATA_DIR.")
        self.spectrogram_aug = AudioAugmentationPipeline() if augment else None
        self.waveform_noise = WaveformNoise() if augment else None
        self.pitch_shift = PitchShift() if augment and use_pitch_shift else None
        self.time_stretch = TimeStretch() if augment and use_time_stretch else None
        self.deterministic = deterministic
        self.unreadable = set()

    def __len__(self):
        return len(self.audio_files)

    def _view_offsets(self, samples):
        excess = max(0, samples - CLIP_SAMPLES)
        if self.deterministic:
            first = excess // 3
            return first, min(excess, first + config.SAMPLE_RATE)
        first = np.random.randint(excess + 1)
        second = np.random.randint(max(0, first - config.SAMPLE_RATE), min(excess, first + config.SAMPLE_RATE) + 1)
        return first, second

    def _load_views(self, path):
        try:
            info = sf.info(str(path))
        except (OSError, ValueError, RuntimeError):
            waveform = load_audio(path)
            return waveform, self._view_offsets(waveform.shape[-1])

        rate = config.SAMPLE_RATE
        samples = (info.frames * rate + info.samplerate - 1) // info.samplerate
        offsets = self._view_offsets(samples)
        # Whole-second bounds preserve the resampling phase and leave room for its filter.
        start = max(0, min(offsets) // rate - 1)
        end = (max(offsets) + CLIP_SAMPLES + rate - 1) // rate + 1
        waveform = load_audio(path, offset=start, duration=end - start)
        return waveform, tuple(offset - start * rate for offset in offsets)

    def __getitem__(self, idx):
        path = self.audio_files[idx]
        if path in self.unreadable:
            return None
        try:
            waveform, offsets = self._load_views(path)
        except ValueError as error:
            warnings.warn(str(error), stacklevel=2)
            self.unreadable.add(path)
            return None

        if self.deterministic:
            # Validate the retrieval task: match a clean catalog window to a noisy query.
            query = waveform[..., offsets[1]:offsets[1] + CLIP_SAMPLES]
            query = mix_noise(query, config.VAL_SNR_DB, rng=np.random.default_rng(idx))
            return clip_spectrogram(waveform, offsets[0]), clip_spectrogram(query, 0)

        def make_view(offset):
            clip = waveform[..., offset:offset + CLIP_SAMPLES]
            if self.pitch_shift is not None and np.random.random() > 0.5:
                clip = self.pitch_shift(clip)
            if self.time_stretch is not None and np.random.random() > 0.5:
                clip = self.time_stretch(clip)
            if self.waveform_noise is not None:
                clip = self.waveform_noise(clip)
            spec = clip_spectrogram(clip, 0)
            return self.spectrogram_aug(spec) if self.spectrogram_aug is not None else spec

        return make_view(offsets[0]), make_view(offsets[1])


def collate_fn(batch):
    readable = [item for item in batch if item is not None]
    return default_collate(readable) if readable else None
