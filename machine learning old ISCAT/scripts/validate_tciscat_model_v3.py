import os
import gc
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
import imageio.v2 as imageio
import cv2
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm


# =========================
# I/O & preprocessing
# =========================
def read_tiff_image(path: str) -> np.ndarray:
    return imageio.imread(path)


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """
    Returns uint8 grayscale image (H, W).
    """
    if img.ndim == 3 and img.shape[2] == 3:
        # imageio -> RGB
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
# Dataset (on-the-fly loading)
# =========================
class ThreeCamTiffDataset(Dataset):
    """
    Directory layout:
      base_path/
        positive/
          cam 1/*.tif
          cam 2/*.tif
          cam 3/*.tif
        negative/
          cam 1/*.tif
          cam 2/*.tif
          cam 3/*.tif

    This dataset matches files by common filename across cam 1/2/3 within each category.
    """
    def __init__(self, base_path: str, categories=("positive", "negative"), resize=(256, 256)):
        self.base_path = base_path
        self.categories = list(categories)

        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(resize),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

        self.samples = []  # list of dict: {paths: [p1,p2,p3], label: int, fname: str, category: str}
        self._build_index()

    def _build_index(self):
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

            if not common_files:
                print(f"[WARN] No common files found in category '{category}'. Skipping.")
                continue

            for fname in common_files:
                paths = [os.path.join(cam_folders[i], fname) for i in range(3)]
                self.samples.append({
                    "paths": paths,
                    "label": label,
                    "fname": fname,
                    "category": category
                })

            print(f"In category '{category}', indexed {len(common_files)} common files.", flush=True)

        if len(self.samples) == 0:
            raise RuntimeError("No samples indexed. Check your directory structure and tif files.")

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
        tensor = self.transform(img_stack)  # (3,256,256) float32
        return tensor, torch.tensor(label, dtype=torch.long)


# =========================
# Load ResNet checkpoint (your .pth format)
# =========================
def _normalize_state_dict_keys(state_dict: dict) -> dict:
    """
    Removes common prefixes like 'model.' and 'module.'.
    """
    out = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            k = k.replace("model.", "", 1)
        if k.startswith("module."):
            k = k.replace("module.", "", 1)
        out[k] = v
    return out


def _infer_resnet_variant(state_dict: dict) -> str:
    """
    Heuristic: infer resnet18 vs resnet34 based on number of blocks in layer3/4.
    Keys look like: layer3.0.*, layer3.1.*, ...
    resnet18: layer3 has 2 blocks (0,1); layer4 has 2 blocks
    resnet34: layer3 has 6 blocks (0..5); layer4 has 3 blocks (0..2)
    """
    layer3_blocks = set()
    layer4_blocks = set()
    for k in state_dict.keys():
        if k.startswith("layer3."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer3_blocks.add(int(parts[1]))
        if k.startswith("layer4."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer4_blocks.add(int(parts[1]))

    max3 = max(layer3_blocks) if layer3_blocks else -1
    max4 = max(layer4_blocks) if layer4_blocks else -1

    # crude but works for standard torchvision layouts
    if max3 >= 5 or max4 >= 2:
        return "resnet34"
    return "resnet18"


def build_resnet_for_checkpoint(state_dict: dict, num_classes: int = 2) -> nn.Module:
    """
    Your checkpoint has keys like 'fc.1.weight', so training used:
      model.fc = nn.Sequential(..., nn.Linear(..., num_classes))
    We'll mirror that.
    """
    variant = _infer_resnet_variant(state_dict)
    if variant == "resnet34":
        model = models.resnet34(weights=None)
    else:
        model = models.resnet18(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, num_classes)
    )
    return model


def load_model_from_pth(model_path: str, device: torch.device, num_classes: int = 2) -> nn.Module:
    raw = torch.load(model_path, map_location="cpu")

    # Handle checkpoint wrappers
    if isinstance(raw, dict) and "state_dict" in raw:
        state_dict = raw["state_dict"]
    elif isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
    else:
        state_dict = raw

    state_dict = _normalize_state_dict_keys(state_dict)

    model = build_resnet_for_checkpoint(state_dict, num_classes=num_classes)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    return model


# =========================
# Grad-CAM (ResNet-compatible)
# =========================
class GradCAM:
    def __init__(self, model: nn.Module, target_layers):
        """
        target_layers: list of module names in model.named_modules(), e.g.
          ['layer1','layer2','layer3','layer4'] or ['layer4.1.conv2']
        """
        self.model = model
        self.target_layers = target_layers
        self.gradients = {}
        self.activations = {}
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if name in self.target_layers:
                fwd = module.register_forward_hook(self._save_activation(name))
                bwd = module.register_full_backward_hook(self._save_gradient(name))
                self.hooks.append(fwd)
                self.hooks.append(bwd)

    def _save_activation(self, name):
        def hook(module, inp, out):
            self.activations[name] = out.detach()
        return hook

    def _save_gradient(self, name):
        def hook(module, grad_in, grad_out):
            self.gradients[name] = grad_out[0].detach()
        return hook

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()

    def generate_heatmap(self, input_tensor, target_label: int):
        """
        input_tensor shape: (1,C,H,W)
        """
        self.model.zero_grad(set_to_none=True)
        output = self.model(input_tensor)  # ResNet logits: (1,num_classes)
        loss = output[0, target_label]
        loss.backward(retain_graph=True)

        heatmaps = {}
        for name in self.target_layers:
            gradients = self.gradients.get(name)
            activations = self.activations.get(name)
            if gradients is None or activations is None:
                print(f"[WARN] No gradients/activations for layer {name}")
                continue

            # gradients: (1,C,H,W), activations: (1,C,H,W)
            pooled = torch.mean(gradients, dim=[0, 2, 3])  # (C,)
            act = activations[0]  # (C,H,W)

            for c in range(act.shape[0]):
                act[c] *= pooled[c]

            heatmap = act.mean(dim=0).cpu().numpy()
            heatmap = np.maximum(heatmap, 0)
            mx = np.max(heatmap)
            heatmap = heatmap / mx if mx != 0 else heatmap
            heatmaps[name] = cv2.resize(heatmap, (256, 256))

        return heatmaps


# =========================
# Visualization helpers
# =========================
def visualize_feature_space(features: torch.Tensor, labels: torch.Tensor, output_dir: str, max_points: int = 1200):
    features_np = features.numpy()
    labels_np = labels.numpy()

    n = features_np.shape[0]
    if n > max_points:
        idx = np.random.choice(n, max_points, replace=False)
        features_np = features_np[idx]
        labels_np = labels_np[idx]
        print(f"t-SNE subsample: {n} -> {max_points}", flush=True)

    tsne = TSNE(n_components=2, random_state=42)
    reduced = tsne.fit_transform(features_np)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=labels_np, cmap='coolwarm', alpha=0.6)
    plt.title('t-SNE Visualization of Feature Space')
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.legend(handles=scatter.legend_elements()[0], labels=['Positive', 'Negative'])
    save_path = os.path.join(output_dir, 'feature_space_tsne.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Feature Space Visualization to {save_path}", flush=True)


def visualize_feature_maps_resnet(model, input_tensor, device='cpu', output_dir=None, sample_id=0, category='unknown'):
    """
    Grab outputs from layer1..layer4 via forward hooks and visualize first 64 channels each.
    """
    model.eval()
    x = input_tensor.unsqueeze(0).to(device)

    feats = {}
    hooks = []
    for lname in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(model, lname)
        hooks.append(layer.register_forward_hook(lambda m, i, o, n=lname: feats.__setitem__(n, o.detach())))

    with torch.no_grad():
        _ = model(x)

    for hk in hooks:
        hk.remove()

    for lname, feat in feats.items():
        feat = feat.cpu().squeeze(0)  # (C,H,W)
        num_channels = feat.shape[0]
        cols = 8
        rows = 8
        fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 2.5))
        axes = np.array(axes).reshape(-1)

        max_ch = min(num_channels, 64)
        for j in range(max_ch):
            axes[j].imshow(feat[j], cmap='viridis')
            axes[j].axis('off')
        for j in range(max_ch, len(axes)):
            axes[j].axis('off')

        plt.tight_layout()
        save_path = os.path.join(output_dir, f'{category}_feature_maps_{lname}_sample{sample_id}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved feature maps for {lname} to {save_path}", flush=True)


def grad_cam_visualize(gradcam: GradCAM, input_tensor, target_label, device='cpu',
                       output_dir=None, sample_id=0, category='unknown'):
    heatmaps = gradcam.generate_heatmap(input_tensor.unsqueeze(0).to(device), target_label)

    if len(heatmaps) == 0:
        print("[WARN] No heatmaps generated.", flush=True)
        return

    fig, axes = plt.subplots(1, len(heatmaps), figsize=(20, 5))
    if len(heatmaps) == 1:
        axes = [axes]

    input_image = input_tensor.cpu().permute(1, 2, 0).numpy()
    input_image = np.clip(input_image, 0, 1)

    for ax, (name, heatmap) in zip(axes, heatmaps.items()):
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = heatmap_color.astype(np.float32) / 255
        cam = heatmap_color + input_image
        mx = np.max(cam)
        cam = cam / mx if mx != 0 else cam

        ax.imshow(cam)
        ax.axis('off')
        ax.set_title(f"Grad-CAM {name}")

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'gradcam_sample{sample_id}_{category}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Grad-CAM for Sample {sample_id} ({category}) to {save_path}", flush=True)


def saliency_map(model, input_tensor, target_label, device='cpu', output_dir=None, sample_id=0):
    model.eval()
    model.to(device)

    x = input_tensor.unsqueeze(0).to(device).requires_grad_(True)
    output = model(x)
    loss = output[0, target_label]
    loss.backward()

    saliency = x.grad.abs().squeeze().detach().cpu().numpy()  # (C,H,W)
    saliency = np.max(saliency, axis=0)  # (H,W)
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-10)

    plt.figure(figsize=(6, 6))
    plt.imshow(saliency, cmap='hot')
    plt.title(f'Saliency Map Sample {sample_id}')
    plt.axis('off')
    plt.colorbar()
    save_path = os.path.join(output_dir, f'saliency_map_sample{sample_id}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Saliency Map for Sample {sample_id} to {save_path}", flush=True)


def visualize_filters_resnet(model, output_dir=None):
    """
    Visualize conv1 filters only (ResNet doesn't have conv2/3/4 attributes like your old SimpleCNN).
    """
    layer = model.conv1
    weights = layer.weight.data.cpu().numpy()  # (out_ch, in_ch, k, k)

    num_filters = weights.shape[0]
    cols = 8
    rows = (num_filters + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 2.5))
    axes = np.array(axes).reshape(-1)

    for i in range(num_filters):
        filt = weights[i]                 # (in_ch,k,k)
        filt_mean = np.mean(filt, axis=0) # (k,k)
        axes[i].imshow(filt_mean, cmap='viridis')
        axes[i].axis('off')

    for i in range(num_filters, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'filters_conv1.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved filter visualization for conv1 to {save_path}", flush=True)


# =========================
# Validation (ResNet + hook for features)
# =========================
def validate_model(model, criterion, data_loader, device='cpu', output_dir=None, base_path=None, max_tsne_points=1200):
    model.eval()
    running_loss = 0.0
    correct = 0
    n_total = 0

    feat_buf = []
    lab_buf = []

    activations = {}

    def hook_fn(module, inp, out):
        activations["layer4"] = out.detach()

    h = model.layer4.register_forward_hook(hook_fn)

    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc="Validating"):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            n_total += inputs.size(0)

            feats = activations["layer4"]  # (N,512,H,W) for resnet18/34
            feat_buf.append(feats.view(feats.size(0), -1).cpu())
            lab_buf.append(labels.cpu())

    h.remove()

    total_loss = running_loss / n_total
    accuracy = 100.0 * correct / n_total

    print(f"Validation Loss: {total_loss:.4f}, Validation Accuracy: {accuracy:.2f}%", flush=True)
    if base_path:
        print(f"Dataset folder: {os.path.basename(base_path)}", flush=True)

    feats = torch.cat(feat_buf, dim=0)
    labs = torch.cat(lab_buf, dim=0)
    visualize_feature_space(feats, labs, output_dir, max_points=max_tsne_points)

    return total_loss, accuracy


# =========================
# Main
# =========================
def main():
    import datetime
    import traceback

    output_dir = f"validation_output_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created output directory: {output_dir}", flush=True)

    try:
        # ====== EDIT THESE PATHS ======
        base_path = r"C:\Users\devon\Desktop\machine\machine\9.30\80nm AgPA BGC new cell"
        model_path = r"final_model_state_dict.pth"
        categories = ['positive', 'negative']
        # =============================

        print("Building dataset index...", flush=True)
        dataset = ThreeCamTiffDataset(base_path=base_path, categories=categories, resize=(256, 256))
        print("Dataset ready.", flush=True)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}", flush=True)

        # CUDA sanity check
        if device.type == "cuda":
            print("CUDA sanity check: allocating a small tensor...", flush=True)
            x = torch.randn(8, 3, 32, 32, device=device)
            _ = x.mean()
            torch.cuda.synchronize()
            del x
            print("CUDA sanity check PASSED.", flush=True)

        # DataLoader
        batch_size = 32
        num_workers = 0
        pin_memory = (device.type == "cuda")

        print("Creating DataLoader...", flush=True)
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        print("DataLoader created.", flush=True)

        # Load model
        abs_model_path = os.path.abspath(model_path)
        print(f"Checking model file: {abs_model_path}", flush=True)
        if not os.path.exists(model_path):
            print(f"Model file {model_path} does not exist. Exiting.", flush=True)
            return

        print("Loading weights + building ResNet model...", flush=True)
        model = load_model_from_pth(model_path=model_path, device=device, num_classes=2)
        print("Model loaded.", flush=True)

        # Grad-CAM init (ResNet layer targets)
        target_layers = ['layer1', 'layer2', 'layer3', 'layer4']
        gradcam = GradCAM(model, target_layers)
        print("GradCAM ready.", flush=True)

        # Validate
        print("Starting model validation...", flush=True)
        criterion = nn.CrossEntropyLoss()
        validate_model(model, criterion, data_loader, device=device, output_dir=output_dir, base_path=base_path, max_tsne_points=1200)

        # Visualize a few samples
        print("Running sample visualizations...", flush=True)
        sample_indices = [0, 1]
        for idx in sample_indices:
            sample_input, sample_label = dataset[idx]
            cat = 'positive' if sample_label.item() == 0 else 'negative'
            print(f"Visualizing for sample {idx} ({cat})", flush=True)

            visualize_feature_maps_resnet(model, sample_input, device=device, output_dir=output_dir, sample_id=idx, category=cat)
            grad_cam_visualize(gradcam, sample_input, target_label=sample_label.item(), device=device,
                               output_dir=output_dir, sample_id=idx, category=cat)
            saliency_map(model, sample_input, target_label=sample_label.item(), device=device,
                         output_dir=output_dir, sample_id=idx)

        # Filters
        print("Visualizing filters...", flush=True)
        visualize_filters_resnet(model, output_dir=output_dir)

        # Cleanup
        gradcam.remove_hooks()
        gc.collect()
        print("All done.", flush=True)

    except Exception as e:
        err_path = os.path.join(output_dir, "debug_error.txt")
        with open(err_path, "w", encoding="utf-8") as f:
            f.write("Exception occurred:\n")
            f.write(str(e) + "\n\n")
            f.write(traceback.format_exc())
        print(f"[ERROR] Exception occurred. Written to {err_path}", flush=True)
        raise


if __name__ == "__main__":
    main()