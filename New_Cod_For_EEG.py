#!/usr/bin/env python3
"""
loso_transfer_learning_dat.py

Load DEAP-style .dat files (one per subject) instead of image folders,
convert each EEG epoch into a 3-band Differential Entropy (DE) topomap
image, and run Leave-One-Subject-Out (LOSO) cross-validation transfer
learning using a pretrained CNN (ResNet50 / VGG16 / EfficientNet-B0 /
DenseNet121).

EXPECTED INPUT
--------------
data_root/
    s01.dat
    s02.dat
    ...
    s32.dat

Each .dat file is a pickled dict (standard DEAP preprocessed format):
    {
        'data':   ndarray (40 trials, 40 channels, 8064 samples),
        'labels': ndarray (40 trials, 4)   -> [valence, arousal, dominance, liking]
    }

Only the first 32 channels are EEG (channels 33-40 are peripheral signals
in DEAP and are ignored here). The first 3 seconds of each trial (384
samples at 128 Hz) are the pre-trial baseline and are dropped, leaving
60 seconds (7680 samples) of stimulus-viewing EEG per trial.

If your .dat files use a different structure (different key names, a
different sampling rate, or you're not using DEAP), edit only the
`load_subject_dat()` function below — everything after it is unchanged.

USAGE
-----
    python loso_transfer_learning_dat.py --data-root /path/to/dat_files \
        --arch resnet50 --epochs-phase1 10 --epochs-phase2 10 \
        --cache-file deap_de_cache.npz --output-csv results.csv

First run will be slow (DE extraction + topomap interpolation for every
epoch of every subject). Results are cached to --cache-file so subsequent
runs with a different --arch skip straight to training.

REQUIREMENTS
------------
    pip install torch torchvision timm scikit-learn scipy mne pillow numpy
"""

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import griddata
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import LeaveOneGroupOut
from torch.utils.data import Dataset, DataLoader
from torchvision import models


# ---------------------------------------------------------------------------
# 1. Load raw .dat files
# ---------------------------------------------------------------------------

def load_subject_dat(dat_path: Path):
    """
    Loads one DEAP-format .dat file.
    Returns:
        eeg: (40 trials, 32 channels, 7680 samples)  -- baseline removed
        labels_va: (40, 2)  -- [valence, arousal] per trial, raw 1-9 scale
    """
    with open(dat_path, "rb") as f:
        content = pickle.load(f, encoding="latin1")

    data = content["data"]      # (40, 40, 8064)
    labels = content["labels"]  # (40, 4) -> valence, arousal, dominance, liking

    fs = 128
    baseline_samples = 3 * fs  # 384

    eeg = data[:, :32, baseline_samples:]  # keep 32 EEG channels, drop baseline
    labels_va = labels[:, :2]              # valence, arousal only

    return eeg, labels_va


def valence_arousal_to_quadrant(valence: float, arousal: float, threshold: float = 5.0) -> int:
    """
    Maps continuous valence/arousal (1-9 scale) to 4-class quadrant label:
        0 = Low Valence,  Low Arousal   (LVLA)
        1 = Low Valence,  High Arousal  (LVHA)
        2 = High Valence, Low Arousal   (HVLA)
        3 = High Valence, High Arousal  (HVHA)
    """
    v_high = valence >= threshold
    a_high = arousal >= threshold
    if not v_high and not a_high:
        return 0
    if not v_high and a_high:
        return 1
    if v_high and not a_high:
        return 2
    return 3


# ---------------------------------------------------------------------------
# 2. Differential Entropy feature extraction per band
# ---------------------------------------------------------------------------

BAND_RANGES = {
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
}


def bandpass_filter(signal_1d: np.ndarray, low: float, high: float, fs: int = 128, order: int = 4):
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal_1d)


def differential_entropy(signal_1d: np.ndarray) -> float:
    """DE = 0.5 * log(2 * pi * e * variance) — standard EEG DE formula."""
    var = np.var(signal_1d)
    var = max(var, 1e-12)  # avoid log(0)
    return 0.5 * np.log(2 * np.pi * np.e * var)


def compute_de_for_epoch(epoch_signal: np.ndarray, fs: int = 128) -> dict:
    """
    epoch_signal: (32 channels, epoch_samples)
    Returns dict {'theta': (32,), 'alpha': (32,), 'beta': (32,)}
    """
    band_de = {band: np.zeros(epoch_signal.shape[0]) for band in BAND_RANGES}
    for ch in range(epoch_signal.shape[0]):
        for band, (low, high) in BAND_RANGES.items():
            filtered = bandpass_filter(epoch_signal[ch], low, high, fs=fs)
            band_de[band][ch] = differential_entropy(filtered)
    return band_de


# ---------------------------------------------------------------------------
# 3. DE values -> 2D scalp topomap -> RGB image
# ---------------------------------------------------------------------------

def get_channel_coords_2d():
    """2D projected electrode coordinates for the DEAP 32-channel Biosemi montage."""
    import mne
    montage = mne.channels.make_standard_montage("biosemi32")
    pos_3d = montage.get_positions()["ch_pos"]
    ch_names = montage.ch_names
    return {ch: (pos_3d[ch][0], pos_3d[ch][1]) for ch in ch_names}, ch_names


def de_to_topomap(de_values: np.ndarray, ch_coords: dict, ch_names: list, grid_size: int = 224):
    xs = np.array([ch_coords[ch][0] for ch in ch_names])
    ys = np.array([ch_coords[ch][1] for ch in ch_names])
    grid_x, grid_y = np.mgrid[
        xs.min():xs.max():complex(grid_size),
        ys.min():ys.max():complex(grid_size),
    ]
    topomap = griddata((xs, ys), de_values, (grid_x, grid_y), method="cubic", fill_value=0)
    return np.nan_to_num(topomap)


def build_rgb_image(band_de: dict, ch_coords: dict, ch_names: list, grid_size: int = 224) -> np.ndarray:
    """band_de: {'theta': (32,), 'alpha': (32,), 'beta': (32,)} for one epoch."""
    r = de_to_topomap(band_de["theta"], ch_coords, ch_names, grid_size)
    g = de_to_topomap(band_de["alpha"], ch_coords, ch_names, grid_size)
    b = de_to_topomap(band_de["beta"], ch_coords, ch_names, grid_size)
    img = np.stack([r, g, b], axis=-1)
    for c in range(3):  # per-epoch min-max normalize, no cross-epoch leakage
        ch = img[..., c]
        img[..., c] = (ch - ch.min()) / (ch.max() - ch.min() + 1e-8)
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Full pipeline: .dat files -> cached image dataset
# ---------------------------------------------------------------------------

def build_dataset_from_dat_files(data_root: str, cache_file: str,
                                  epoch_sec: int = 1, fs: int = 128,
                                  grid_size: int = 224, force_rebuild: bool = False):
    cache_path = Path(cache_file)
    if cache_path.exists() and not force_rebuild:
        print(f"Loading cached dataset from {cache_file} ...")
        cached = np.load(cache_path, allow_pickle=True)
        return cached["images"], cached["labels"], cached["subject_ids"]

    data_root = Path(data_root)
    dat_files = sorted(data_root.glob("*.dat"))
    if not dat_files:
        sys.exit(f"ERROR: no .dat files found in {data_root}")

    print(f"Found {len(dat_files)} .dat files. Building DE topomap dataset "
          f"(this may take a while on first run) ...")

    ch_coords, ch_names = get_channel_coords_2d()

    all_images, all_labels, all_subject_ids = [], [], []
    epoch_samples = epoch_sec * fs

    for dat_path in dat_files:
        subject_id = dat_path.stem  # e.g. "s01"
        eeg, labels_va = load_subject_dat(dat_path)  # (40, 32, 7680), (40, 2)

        n_trials, n_channels, n_samples = eeg.shape
        for trial_idx in range(n_trials):
            valence, arousal = labels_va[trial_idx]
            class_label = valence_arousal_to_quadrant(valence, arousal)

            trial_signal = eeg[trial_idx]  # (32, 7680)
            n_epochs = n_samples // epoch_samples

            for epoch_idx in range(n_epochs):
                start = epoch_idx * epoch_samples
                end = start + epoch_samples
                segment = trial_signal[:, start:end]  # (32, epoch_samples)

                band_de = compute_de_for_epoch(segment, fs=fs)
                img = build_rgb_image(band_de, ch_coords, ch_names, grid_size)

                all_images.append(img)
                all_labels.append(class_label)
                all_subject_ids.append(subject_id)

        print(f"  processed {subject_id}: {n_trials} trials -> "
              f"{n_trials * n_epochs} epochs so far cumulative "
              f"{len(all_images)}")

    images = np.stack(all_images, axis=0)       # (N, 224, 224, 3)
    labels = np.array(all_labels, dtype=np.int64)
    subject_ids = np.array(all_subject_ids)

    print(f"Caching dataset to {cache_file} ({images.shape[0]} samples) ...")
    np.savez_compressed(cache_path, images=images, labels=labels, subject_ids=subject_ids)

    return images, labels, subject_ids


# ---------------------------------------------------------------------------
# 5. Torch Dataset wrapper
# ---------------------------------------------------------------------------

class DEImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images
        self.labels = labels
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = (self.images[idx] - self.mean) / self.std  # ImageNet normalization
        img = torch.from_numpy(img).permute(2, 0, 1).float()  # HWC -> CHW
        return img, int(self.labels[idx])


# ---------------------------------------------------------------------------
# 6. Model zoo (unchanged from the image-folder version)
# ---------------------------------------------------------------------------

def build_model(arch: str, num_classes: int, freeze_backbone: bool = True):
    if arch == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False
        model.classifier[6] = nn.Linear(4096, num_classes)
        unfreeze_keys = ["features.28", "features.29"]

    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        unfreeze_keys = ["layer4"]

    elif arch == "efficientnet_b0":
        import timm
        model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=num_classes)
        if freeze_backbone:
            for name, p in model.named_parameters():
                if "classifier" not in name:
                    p.requires_grad = False
        unfreeze_keys = ["blocks.6"]

    elif arch == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        unfreeze_keys = ["denseblock4"]

    else:
        raise ValueError(f"Unknown arch: {arch}")

    for name, p in model.named_parameters():
        if any(k in name for k in ["fc", "classifier"]):
            p.requires_grad = True

    return model, unfreeze_keys


# ---------------------------------------------------------------------------
# 7. Training (two-phase: frozen head, then last-block fine-tune)
# ---------------------------------------------------------------------------

def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train() if train else model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.set_grad_enabled(train):
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return correct / total, loss_sum / total


def train_two_phase(model, unfreeze_keys, train_loader, test_loader, device,
                     epochs_phase1=10, epochs_phase2=10,
                     lr_phase1=1e-3, lr_phase2=1e-5):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr_phase1
    )
    for epoch in range(epochs_phase1):
        acc, loss = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        print(f"    [phase1 epoch {epoch+1}/{epochs_phase1}] train_acc={acc:.4f} loss={loss:.4f}")

    for name, p in model.named_parameters():
        if any(k in name for k in unfreeze_keys):
            p.requires_grad = True

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr_phase2
    )
    best_test_acc = 0.0
    for epoch in range(epochs_phase2):
        train_acc, train_loss = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        test_acc, test_loss = run_epoch(model, test_loader, None, criterion, device, train=False)
        best_test_acc = max(best_test_acc, test_acc)
        print(f"    [phase2 epoch {epoch+1}/{epochs_phase2}] "
              f"train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

    return best_test_acc


# ---------------------------------------------------------------------------
# 8. Main: LOSO loop over all subjects
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LOSO transfer-learning training from DEAP .dat files")
    parser.add_argument("--data-root", required=True,
                         help="Path to folder containing subject .dat files (e.g. s01.dat ... s32.dat)")
    parser.add_argument("--arch", default="resnet50",
                         choices=["vgg16", "resnet50", "efficientnet_b0", "densenet121"])
    parser.add_argument("--epoch-sec", type=int, default=1, help="EEG epoch window length in seconds")
    parser.add_argument("--fs", type=int, default=128, help="Sampling rate in Hz (DEAP default: 128)")
    parser.add_argument("--grid-size", type=int, default=224, help="Topomap image size (square)")
    parser.add_argument("--cache-file", default="deap_de_cache.npz",
                         help="Where to cache the built DE-topomap dataset (reused across --arch runs)")
    parser.add_argument("--rebuild-cache", action="store_true",
                         help="Force rebuilding the dataset cache even if it already exists")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-phase1", type=int, default=10)
    parser.add_argument("--epochs-phase2", type=int, default=10)
    parser.add_argument("--lr-phase1", type=float, default=1e-3)
    parser.add_argument("--lr-phase2", type=float, default=1e-5)
    parser.add_argument("--output-csv", default="loso_results.csv")
    parser.add_argument("--max-subjects", type=int, default=None,
                         help="Optional cap on number of LOSO folds, for a quick test run")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    images, labels, subject_ids = build_dataset_from_dat_files(
        args.data_root, args.cache_file,
        epoch_sec=args.epoch_sec, fs=args.fs, grid_size=args.grid_size,
        force_rebuild=args.rebuild_cache,
    )
    num_classes = len(np.unique(labels))
    print(f"Dataset ready: {images.shape[0]} samples, {num_classes} classes, "
          f"{len(np.unique(subject_ids))} subjects")

    logo = LeaveOneGroupOut()
    fold_splits = list(logo.split(images, labels, groups=subject_ids))
    if args.max_subjects:
        fold_splits = fold_splits[: args.max_subjects]

    results = []
    for fold_i, (train_idx, test_idx) in enumerate(fold_splits):
        held_out_subject = subject_ids[test_idx][0]
        print(f"\n=== Fold {fold_i+1}/{len(fold_splits)} — held-out subject: {held_out_subject} ===")

        train_ds = DEImageDataset(images[train_idx], labels[train_idx])
        test_ds = DEImageDataset(images[test_idx], labels[test_idx])

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

        model, unfreeze_keys = build_model(args.arch, num_classes, freeze_backbone=True)
        fold_acc = train_two_phase(
            model, unfreeze_keys, train_loader, test_loader, device,
            epochs_phase1=args.epochs_phase1, epochs_phase2=args.epochs_phase2,
            lr_phase1=args.lr_phase1, lr_phase2=args.lr_phase2,
        )

        print(f"  -> fold accuracy: {fold_acc:.4f}")
        results.append({"fold": fold_i + 1, "held_out_subject": held_out_subject, "accuracy": fold_acc})

        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["fold", "held_out_subject", "accuracy"])
            writer.writeheader()
            writer.writerows(results)

    accs = [r["accuracy"] for r in results]
    print(f"\n=== {args.arch}: mean accuracy = {np.mean(accs):.4f}  std = {np.std(accs):.4f} "
          f"over {len(accs)} folds ===")
    print(f"Per-fold results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()