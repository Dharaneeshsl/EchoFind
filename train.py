"""Train and resume the EchoFind SimCLR model."""
import argparse
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import config
from dataset import ContrastiveAudioDataset, collate_fn
from loss import NTXentLoss
from model import SimCLRModel


def set_seed(seed=config.RANDOM_SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EpochDeadlineReached(Exception):
    """Stop an unfinished epoch when the training time budget expires."""


def run_epoch(
    model, loader, criterion, device, optimizer=None, scaler=None, *, amp=False,
    accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS, deadline=None,
):
    training = optimizer is not None
    model.train(training)
    weighted_loss = 0.0
    examples = 0
    first_views, second_views = [], []

    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            if deadline is not None and monotonic() >= deadline:
                raise EpochDeadlineReached
            if batch is not None:
                view1, view2 = (view.to(device, non_blocking=True) for view in batch)
                with torch.amp.autocast(device.type, enabled=amp):
                    z1, z2 = model(torch.cat((view1, view2))).chunk(2)
                first_views.append(z1)
                second_views.append(z2)

            if step % accumulation_steps and step != len(loader):
                continue
            if not first_views:
                continue
            z1, z2 = torch.cat(first_views), torch.cat(second_views)
            first_views.clear()
            second_views.clear()
            count = len(z1)
            if count < 2:
                continue

            # Keep the similarity matrix and temperature scaling in float32.
            loss = criterion(z1.float(), z2.float())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite contrastive loss. Training stopped.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if step % 25 == 0 or step == len(loader):
                    print(f"  Batch {step}/{len(loader)} | loss {loss.item():.4f}", flush=True)
            weighted_loss += loss.item() * count
            examples += count

    if not examples:
        raise ValueError("An epoch needs at least two readable tracks per split.")
    return weighted_loss / examples, examples


def atomic_save(data, path):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(
    epochs=config.NUM_EPOCHS, batch_size=config.BATCH_SIZE, require_cuda=False, *,
    use_amp=config.USE_AMP, use_cudnn=True, accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
    time_limit_minutes=None, initialize_from=None, check_only=False,
):
    if min(epochs, batch_size, accumulation_steps) < 1:
        raise ValueError("Epochs, batch size, and accumulation steps must be positive.")
    if batch_size * accumulation_steps < 2:
        raise ValueError("The effective batch size must be at least two tracks for contrastive learning.")
    deadline = None
    if time_limit_minutes is not None:
        if not math.isfinite(time_limit_minutes) or time_limit_minutes <= 0:
            raise ValueError("The training time limit must be positive and finite.")
        deadline = monotonic() + time_limit_minutes * 60
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access the GPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"{'Preflight' if check_only else 'Training'} device: {device_name}", flush=True)
    torch.backends.cudnn.enabled = use_cudnn
    amp = device.type == "cuda" and use_amp
    set_seed()
    data_dir = Path(config.DATA_DIR)
    dataset = ContrastiveAudioDataset(data_dir)
    count = len(dataset)
    if count < 4:
        raise ValueError("Training needs at least four audio files for disjoint training and validation splits.")

    manifest = hashlib.sha256()
    for path in dataset.audio_files:
        stat = path.stat()
        manifest.update(repr((path.relative_to(data_dir).as_posix(), stat.st_size, stat.st_mtime_ns)).encode())
    signature = {
        "catalog": manifest.hexdigest(),
        "epochs": epochs,
        "batch_size": batch_size,
        "amp": amp,
        "cudnn": use_cudnn,
        "accumulation_steps": accumulation_steps,
        "learning_rate": config.LEARNING_RATE,
        "temperature": config.TEMPERATURE,
        "seed": config.RANDOM_SEED,
        "validation_fraction": config.VAL_SPLIT,
        "waveform_augmentation": repr((
            config.WAVEFORM_NOISE_PROB, config.WAVEFORM_SNR_DB, config.SHORT_CLIP_PROB,
            config.SHORT_CLIP_SECONDS, config.VAL_SNR_DB,
        )),
    }
    indices = np.random.default_rng(config.RANDOM_SEED).permutation(count).tolist()
    val_size = max(2, min(count - 2, int(config.VAL_SPLIT * count)))
    validation = ContrastiveAudioDataset(data_dir, augment=False, deterministic=True)
    loader_options = dict(
        batch_size=batch_size, num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn, pin_memory=device.type == "cuda",
        persistent_workers=config.NUM_WORKERS > 0,
    )
    train_loader = DataLoader(Subset(dataset, indices[val_size:]), shuffle=True, **loader_options)
    # Persistent validation workers stay idle during training, so keep fewer of them.
    val_options = {**loader_options, "num_workers": (config.NUM_WORKERS + 1) // 2}
    val_loader = DataLoader(Subset(validation, indices[:val_size]), **val_options)
    print(f"Catalog: {count} files | train: {count - val_size} | validation: {val_size}", flush=True)

    model = SimCLRModel().to(device)
    criterion = NTXentLoss()
    weights_dir = Path(config.WEIGHTS_DIR)
    last_path = weights_dir / "last_model.pth"
    best_path = weights_dir / "best_model.pth"
    encoder_path = weights_dir / "encoder.pth"
    history = []
    best_val = math.inf
    best_epoch = 0
    checkpoint = None
    if last_path.exists():
        if initialize_from is not None:
            raise ValueError("Initialize a separate run in a new ECHOFIND_WEIGHTS_DIR.")
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        previous_signature = checkpoint.get("signature", {})
        changed = sorted(key for key, value in signature.items() if previous_signature.get(key) != value)
        if changed:
            raise ValueError(
                f"Checkpoint differs in {', '.join(changed)}. Use the original catalog and settings to resume, "
                "or set ECHOFIND_WEIGHTS_DIR to a new directory for a separate run."
            )
        if not best_path.is_file():
            raise FileNotFoundError(f"A resume requires the saved best checkpoint at {best_path}.")
        model.load_state_dict(checkpoint["model_state_dict"])
        history = checkpoint["history"]
        best_val = checkpoint["best_val"]
        best_epoch = checkpoint["best_epoch"]
        print(f"Resume checkpoint: {len(history)} completed epoch(s)", flush=True)
    elif initialize_from is not None:
        checkpoint = torch.load(initialize_from, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Initialized model from {initialize_from}", flush=True)

    if check_only:
        samples = batch_size * accumulation_steps
        for name, loader in (("train", train_loader), ("validation", val_loader)):
            subset = Subset(loader.dataset, range(min(samples, len(loader.dataset))))
            probe = DataLoader(subset, **loader_options)
            loss, examples = run_epoch(
                model, probe, criterion, device, amp=amp, accumulation_steps=accumulation_steps,
            )
            print(f"{name}: {examples} readable examples, finite contrastive loss {loss:.4f}", flush=True)
        print("Preflight passed. No training steps or checkpoint writes.")
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if history:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    warmup = min(5, max(1, epochs // 10))
    observed_durations = []
    stop_reason = "epoch_limit"
    for epoch in range(len(history), epochs):
        if deadline is not None and observed_durations:
            expected_duration = sum(observed_durations) / len(observed_durations)
            if monotonic() + expected_duration + 15 >= deadline:
                stop_reason = "time_limit"
                print("Time budget reached. Exporting the best completed epoch.", flush=True)
                break
        if len(history) - best_epoch >= 15:
            stop_reason = "validation_patience"
            print("Early stopping: validation loss has not improved for 15 epochs.")
            break
        set_seed(config.RANDOM_SEED + epoch)
        if epoch < warmup:
            lr = config.LEARNING_RATE * (epoch + 1) / warmup
        else:
            progress = (epoch - warmup) / max(1, epochs - warmup - 1)
            lr = 1e-6 + (config.LEARNING_RATE - 1e-6) * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = lr
        print(f"Epoch {epoch + 1}/{epochs} | learning rate {lr:.6g}", flush=True)
        epoch_started = monotonic()
        try:
            train_loss, train_count = run_epoch(
                model, train_loader, criterion, device, optimizer, scaler, amp=amp,
                accumulation_steps=accumulation_steps, deadline=deadline,
            )
            val_loss, val_count = run_epoch(
                model, val_loader, criterion, device, amp=amp,
                accumulation_steps=accumulation_steps, deadline=deadline,
            )
        except EpochDeadlineReached:
            stop_reason = "time_limit"
            print("Time budget reached during an epoch. Exporting the best completed epoch.", flush=True)
            break
        duration = monotonic() - epoch_started
        observed_durations.append(duration)
        history.append({
            "train_loss": train_loss, "val_loss": val_loss,
            "train_examples": train_count, "val_examples": val_count,
            "duration_seconds": round(duration, 2),
        })
        average_duration = sum(observed_durations) / len(observed_durations)
        remaining = timedelta(seconds=round((epochs - epoch - 1) * average_duration))
        print(
            f"Train loss {train_loss:.4f} | validation loss {val_loss:.4f} | "
            f"epoch time {timedelta(seconds=round(duration))} | ETA to epoch {epochs}: {remaining}",
            flush=True,
        )
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            atomic_save({
                "epoch": best_epoch, "val_loss": best_val, "encoder_state_dict": model.encoder.state_dict(),
                "model_state_dict": model.state_dict(),
            }, best_path)
            atomic_save(model.encoder.state_dict(), encoder_path)
        atomic_save({
            "signature": signature, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scaler_state_dict": scaler.state_dict(),
            "history": history, "best_val": best_val, "best_epoch": best_epoch,
        }, last_path)

    if not history:
        raise RuntimeError("The training time limit expired before a complete epoch could be saved.")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    atomic_save(best["encoder_state_dict"], encoder_path)
    (Path(config.RESULTS_DIR) / "history.json").write_text(json.dumps({
        "epochs_completed": len(history), "best_epoch": best["epoch"], "best_val_loss": best["val_loss"],
        "device": str(device), "catalog_files": count, "history": history,
        "batch_size": batch_size, "accumulation_steps": accumulation_steps, "stop_reason": stop_reason,
        "initialized_from": str(initialize_from) if initialize_from is not None else None,
    }, indent=2), encoding="utf-8")
    print(f"Training completed after {len(history)} epochs. Exported {encoder_path} from epoch {best['epoch']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--accumulation-steps", type=int, default=config.GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--time-limit-minutes", type=float, help="Stop training and export the best completed epoch.")
    parser.add_argument("--initialize-from", type=Path, help="Start a separate run from saved SimCLR model weights.")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Check the run with real audio and forward passes only.")
    parser.add_argument("--no-amp", action="store_true", help="Use full precision.")
    parser.add_argument("--no-cudnn", action="store_true", help="Use native CUDA kernels for convolutions.")
    args = parser.parse_args()
    try:
        train(
            args.epochs, args.batch_size, args.require_cuda,
            use_amp=config.USE_AMP and not args.no_amp, use_cudnn=not args.no_cudnn,
            accumulation_steps=args.accumulation_steps, time_limit_minutes=args.time_limit_minutes,
            initialize_from=args.initialize_from, check_only=args.check_only,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.exit(1, f"{'Preflight' if args.check_only else 'Training'} failed: {error}\n")


if __name__ == "__main__":
    main()
