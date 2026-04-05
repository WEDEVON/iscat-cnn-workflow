import os
import gc
import time
import copy
import warnings
from datetime import datetime
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import imageio.v2 as imageio
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)


# =========================
# I/O & preprocessing
# =========================
def read_tiff_image(path: str) -> np.ndarray:
    return imageio.imread(path)


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """
    Convert to uint8 grayscale (H, W).
    """
    if img.ndim == 3 and img.shape[2] == 3:
        # imageio is usually RGB -> directly to GRAY
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] == 1:
        gray = img[:, :, 0]
    else:
        raise ValueError(f"Unsupported image format: shape={img.shape}, ndim={img.ndim}")

    gray = cv2.convertScaleAbs(gray)  # ensure uint8
    return gray


def stack_images(img1: np.ndarray, img2: np.ndarray, img3: np.ndarray) -> np.ndarray:
    """
    Stack three grayscale images into (H, W, 3) uint8.
    """
    if img1.shape != img2.shape or img1.shape != img3.shape:
        raise ValueError(f"Shape mismatch: {img1.shape}, {img2.shape}, {img3.shape}")
    return np.stack([img1, img2, img3], axis=-1)


# =========================
# Dataset (on-the-fly)
# =========================
class ThreeCamTiffDataset(Dataset):
    """
    base_path/
      positive/cam 1/*.tif
      positive/cam 2/*.tif
      positive/cam 3/*.tif
      negative/cam 1/*.tif
      negative/cam 2/*.tif
      negative/cam 3/*.tif

    Match by common filename within each category across 3 cams.
    """
    def __init__(self, base_path: str, categories=("positive", "negative"), transform=None):
        self.base_path = base_path
        self.categories = list(categories)
        self.transform = transform

        self.samples = []  # list of dict: {paths:[p1,p2,p3], label:int, category:str, fname:str}
        self._build_index()

    def _build_index(self):
        total = 0
        for label, category in enumerate(self.categories):
            cam_folders = [os.path.join(self.base_path, category, f"cam {i}") for i in range(1, 4)]
            for folder in cam_folders:
                if not os.path.exists(folder):
                    raise FileNotFoundError(f"folder not found: {folder}")

            cam_files_list = []
            for folder in cam_folders:
                files = sorted([
                    f for f in os.listdir(folder)
                    if os.path.isfile(os.path.join(folder, f)) and f.lower().endswith(".tif")
                ])
                cam_files_list.append(files)

            common_files = set(cam_files_list[0])
            for files in cam_files_list[1:]:
                common_files &= set(files)
            common_files = sorted(list(common_files))

            print(f"In category '{category}', indexed {len(common_files)} common files.", flush=True)

            for fname in common_files:
                paths = [os.path.join(cam_folders[i], fname) for i in range(3)]
                self.samples.append({
                    "paths": paths,
                    "label": label,
                    "category": category,
                    "fname": fname
                })
            total += len(common_files)

        if total == 0:
            raise RuntimeError("No samples indexed. Check folders and file suffix .tif")

        print(f"Total indexed samples: {len(self.samples)}", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        paths = s["paths"]
        label = s["label"]

        imgs = []
        for p in paths:
            img = read_tiff_image(p)
            gray = preprocess_image(img)
            imgs.append(gray)

        img_stack = stack_images(imgs[0], imgs[1], imgs[2])  # (H,W,3) uint8

        if self.transform is not None:
            x = self.transform(img_stack)
        else:
            # fallback
            x = transforms.ToTensor()(img_stack)

        return x, torch.tensor(label, dtype=torch.long)


# =========================
# Split helper: stratified split by label
# =========================
def stratified_split_indices(labels: np.ndarray, val_ratio=0.2, seed=33):
    """
    Simple stratified split without sklearn.
    """
    rng = np.random.default_rng(seed)
    idx_pos = np.where(labels == 0)[0]
    idx_neg = np.where(labels == 1)[0]

    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)

    n_pos_val = int(len(idx_pos) * val_ratio)
    n_neg_val = int(len(idx_neg) * val_ratio)

    val_idx = np.concatenate([idx_pos[:n_pos_val], idx_neg[:n_neg_val]])
    train_idx = np.concatenate([idx_pos[n_pos_val:], idx_neg[n_neg_val:]])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx.tolist(), val_idx.tolist()


class SubsetDataset(Dataset):
    def __init__(self, dataset: Dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.dataset[self.indices[i]]


# =========================
# Model: ResNet18 transfer
# =========================
class TransferResNet(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.5):
        super().__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def set_trainable_layers(model: TransferResNet, mode="layer3_4_fc"):
    """
    mode:
      - "fc": only fc trainable
      - "layer4_fc": layer4 + fc trainable
      - "layer3_4_fc": layer3 + layer4 + fc trainable   (recommended start)
      - "all": all trainable
    """
    # freeze all
    for p in model.model.parameters():
        p.requires_grad = False

    if mode == "fc":
        for p in model.model.fc.parameters():
            p.requires_grad = True

    elif mode == "layer4_fc":
        for p in model.model.layer4.parameters():
            p.requires_grad = True
        for p in model.model.fc.parameters():
            p.requires_grad = True

    elif mode == "layer3_4_fc":
        for p in model.model.layer3.parameters():
            p.requires_grad = True
        for p in model.model.layer4.parameters():
            p.requires_grad = True
        for p in model.model.fc.parameters():
            p.requires_grad = True

    elif mode == "all":
        for p in model.model.parameters():
            p.requires_grad = True

    else:
        raise ValueError(f"Unknown mode: {mode}")


def build_optimizer(model: TransferResNet, mode="layer3_4_fc",
                    lr_backbone=1e-4, lr_fc=1e-3, weight_decay=1e-4):
    """
    Differential LR: backbone smaller, fc bigger.
    """
    params = []

    if mode in ("layer3_4_fc", "all"):
        params.append({"params": model.model.layer3.parameters(), "lr": lr_backbone})
        params.append({"params": model.model.layer4.parameters(), "lr": lr_backbone})
        params.append({"params": model.model.fc.parameters(), "lr": lr_fc})
    elif mode == "layer4_fc":
        params.append({"params": model.model.layer4.parameters(), "lr": lr_backbone})
        params.append({"params": model.model.fc.parameters(), "lr": lr_fc})
    elif mode == "fc":
        params.append({"params": model.model.fc.parameters(), "lr": lr_fc})
    else:
        raise ValueError(f"Unknown mode: {mode}")

    opt = optim.Adam(params, weight_decay=weight_decay)
    return opt


# =========================
# Train / validate
# =========================
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        running_loss += loss.item() * x.size(0)

        pred = torch.argmax(logits, dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return running_loss / total, 100.0 * correct / total


def train_model(model, train_loader, val_loader, device,
                num_epochs=30, patience=8,
                lr_schedule="cosine",
                output_dir=None):
    criterion = nn.CrossEntropyLoss()

    # choose which layers to train
    train_mode = "layer3_4_fc"  # recommended
    set_trainable_layers(model, mode=train_mode)

    optimizer = build_optimizer(
        model,
        mode=train_mode,
        lr_backbone=1e-4,
        lr_fc=1e-3,
        weight_decay=1e-4
    )

    if lr_schedule == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(10, num_epochs))
    elif lr_schedule == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    else:
        scheduler = None

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    best_acc = -1.0
    best_state = None
    bad_epochs = 0

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        model.train()

        running = 0.0
        total = 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [train]"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running += loss.item() * x.size(0)
            total += x.size(0)

        train_loss = running / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # scheduler
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        dt = time.time() - t0
        current_lr = optimizer.param_groups[-1]["lr"]  # fc group
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_acc={val_acc:.2f}% | lr(fc)={current_lr:.2e} | time={dt:.1f}s",
              flush=True)

        # best checkpoint
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
            if output_dir:
                torch.save(best_state, os.path.join(output_dir, "best_model_state_dict.pth"))
        else:
            bad_epochs += 1

        # early stop
        if bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best model (val_acc={best_acc:.2f}%).", flush=True)

    return history, best_acc


def plot_history(history, output_dir):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training / Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "loss_curve.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["val_acc"], marker="o", label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "val_accuracy_curve.png"))
    plt.close()


# =========================
# Main
# =========================
def main():
    script_name = "train_resnet_threecam"
    output_dir = f"{script_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created output directory: {output_dir}", flush=True)

    # ====== EDIT HERE ======
    base_path = r"C:\Users\devon\Desktop\machine\machine\9.30\80nm AgPA BGC new cell"
    categories = ["positive", "negative"]
    val_ratio = 0.5
    batch_size = 32
    num_epochs = 30
    patience = 4
    num_workers = 0
    # ======================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    # --- transforms ---
    # Legacy experiment note retained during repository cleanup.
    # Legacy experiment note retained during repository cleanup.
    # Legacy experiment note retained during repository cleanup.
    # Legacy experiment note retained during repository cleanup.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    # Build a base dataset just to index samples once
    base_dataset = ThreeCamTiffDataset(base_path=base_path, categories=categories, transform=None)

    # Make labels array for stratified split
    labels_np = np.array([s["label"] for s in base_dataset.samples], dtype=np.int64)
    label_counts = Counter(labels_np.tolist())
    print(f"Label distribution (total): {label_counts}", flush=True)

    train_idx, val_idx = stratified_split_indices(labels_np, val_ratio=val_ratio, seed=33)
    print(f"Split: train={len(train_idx)}, val={len(val_idx)}", flush=True)

    # Create two dataset views with different transforms
    train_dataset_full = ThreeCamTiffDataset(base_path=base_path, categories=categories, transform=train_transform)
    val_dataset_full = ThreeCamTiffDataset(base_path=base_path, categories=categories, transform=val_transform)

    # Use same indices on both (since indexing order is identical by construction)
    train_dataset = SubsetDataset(train_dataset_full, train_idx)
    val_dataset = SubsetDataset(val_dataset_full, val_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False
    )

    # Model
    model = TransferResNet(num_classes=2, dropout_rate=0.5).to(device)

    print("Starting training...", flush=True)
    history, best_acc = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=num_epochs,
        patience=patience,
        lr_schedule="cosine",
        output_dir=output_dir
    )

    # Save final model too
    final_path = os.path.join(output_dir, "final_model_state_dict.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Saved final model to: {final_path}", flush=True)
    print(f"Best val accuracy: {best_acc:.2f}%", flush=True)

    # Plot curves
    plot_history(history, output_dir)
    print(f"Saved training curves to: {output_dir}", flush=True)

    gc.collect()


if __name__ == "__main__":
    main()