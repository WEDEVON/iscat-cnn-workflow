import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import imageio.v2 as imageio
import cv2
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import gc
from collections import Counter
from torchsummary import summary
from ptflops import get_model_complexity_info
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from datetime import datetime
import warnings

# Legacy experiment note retained during repository cleanup.
warnings.filterwarnings("ignore", category=UserWarning)


# Legacy experiment note retained during repository cleanup.
def read_tiff_image(path):
    return imageio.imread(path)


# Legacy experiment note retained during repository cleanup.
def preprocess_image(img):
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        gray = img
    else:
        raise ValueError("Unsupported image format")
    gray = cv2.convertScaleAbs(gray)
    return gray


# Legacy experiment note retained during repository cleanup.
def stack_images(img1, img2, img3):
    return np.stack([img1, img2, img3], axis=-1)


# Legacy experiment note retained during repository cleanup.
def convert_to_tensor(img_stack):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return transform(img_stack)


# Legacy experiment note retained during repository cleanup.
def process_folder(base_path, category, output_dir):
    cam_folders = [os.path.join(base_path, category, f"cam {i}") for i in range(1, 4)]
    outputs = []
    stack_count = 0

    # Legacy experiment note retained during repository cleanup.
    for folder in cam_folders:
        if not os.path.exists(folder):
            print(f"folder {folder} does not exist")
            return None

    # Legacy experiment note retained during repository cleanup.
    cam_files_list = []
    for folder in cam_folders:
        files = sorted([f for f in os.listdir(folder)
                        if os.path.isfile(os.path.join(folder, f)) and f.endswith('.tif')])
        cam_files_list.append(files)

    # Legacy experiment note retained during repository cleanup.
    common_files = set(cam_files_list[0])
    for files in cam_files_list[1:]:
        common_files = common_files.intersection(files)
    common_files = sorted(list(common_files))

    if not common_files:
        print(f"No common files found in {category} category.")
        return None

    for file in common_files:
        imgs = []
        for folder in cam_folders:
            path = os.path.join(folder, file)
            img = preprocess_image(read_tiff_image(path))
            imgs.append(img)
        if len(imgs) == 3:
            img_stack = stack_images(*imgs)
            img_tensor = convert_to_tensor(img_stack)
            outputs.append(img_tensor.unsqueeze(0))
            stack_count += 1
        else:
            print(f"Images for file {file} are incomplete.")

    # Legacy experiment note retained during repository cleanup.
    print(f"In category '{category}', successfully stacked {stack_count} files.")
    if outputs:
        return torch.cat(outputs, 0)
    else:
        return None


# Legacy experiment note retained during repository cleanup.
class TransferResNet(nn.Module):
    def __init__(self, num_classes=2, dropout_rate=0.5):
        super(TransferResNet, self).__init__()
        # Legacy experiment note retained during repository cleanup.
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        num_ftrs = self.model.fc.in_features
        # Legacy experiment note retained during repository cleanup.
        self.model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        feature_maps = []
        x = self.model.conv1(x)
        feature_maps.append(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        feature_maps.append(x)
        x = self.model.layer2(x)
        feature_maps.append(x)
        x = self.model.layer3(x)
        feature_maps.append(x)
        x = self.model.layer4(x)
        feature_maps.append(x)

        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.model.fc(x)
        return x, feature_maps


# Legacy experiment note retained during repository cleanup.
class GradCAM:
    def __init__(self, model, target_layers, output_dir):
        """
        Args:
            Legacy workflow note preserved during cleanup.
            Legacy workflow note preserved during cleanup.
            Legacy workflow note preserved during cleanup.
        """
        self.model = model
        self.target_layers = target_layers
        self.gradients = {}
        self.activations = {}
        self.hooks = []
        self.output_dir = output_dir
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if name in self.target_layers:
                # Legacy experiment note retained during repository cleanup.
                forward_hook = module.register_forward_hook(self.save_activation(name))
                # Legacy experiment note retained during repository cleanup.
                backward_hook = module.register_full_backward_hook(self.save_gradient(name))
                self.hooks.append(forward_hook)
                self.hooks.append(backward_hook)

    def save_activation(self, name):
        def hook(module, input, output):
            self.activations[name] = output.detach()

        return hook

    def save_gradient(self, name):
        def hook(module, grad_input, grad_output):
            self.gradients[name] = grad_output[0].detach()

        return hook

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def generate_heatmap(self, input_tensor, target_label):
        """
        Args:
            Legacy workflow note preserved during cleanup.
            Legacy workflow note preserved during cleanup.
        Returns:
            Legacy workflow note preserved during cleanup.
        """
        self.model.zero_grad()
        output, _ = self.model(input_tensor)
        loss = output[0, target_label]
        loss.backward(retain_graph=True)

        heatmaps = {}
        for name in self.target_layers:
            gradients = self.gradients.get(name, None)
            activations = self.activations.get(name, None)
            if gradients is None or activations is None:
                print(f"No gradients or activations for layer {name}")
                continue
            # Global average pooling on gradients
            pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])  # [channels]
            activations = activations[0]  # [channels, H, W]
            # Legacy experiment note retained during repository cleanup.
            for c in range(activations.shape[0]):
                activations[c, :, :] *= pooled_gradients[c]
            # Legacy experiment note retained during repository cleanup.
            heatmap = activations.mean(dim=0).cpu().numpy()
            heatmap = np.maximum(heatmap, 0)
            heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1
            # Legacy experiment note retained during repository cleanup.
            heatmap = cv2.resize(heatmap, (256, 256))
            heatmaps[name] = heatmap
        return heatmaps


# Legacy experiment note retained during repository cleanup.
def train_model(model, criterion, optimizer, train_loader, val_loader, scheduler, num_epochs=20, device='cpu',
                output_dir=None):
    train_losses = []
    val_losses = []
    val_accuracies = []
    best_val_acc = 0.0
    best_model_state = None
    early_stop_patience = 5
    patience_counter = 0

    for epoch in tqdm(range(num_epochs), desc="Training Epochs"):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs, _ = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        model.eval()
        val_running_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs, _ = model(inputs)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()

        epoch_val_loss = val_running_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        val_accuracy = 100 * val_correct / len(val_loader.dataset)
        val_accuracies.append(val_accuracy)

        # Legacy experiment note retained during repository cleanup.
        scheduler.step()

        epoch_time = time.time() - start_time
        tqdm.write(f"Epoch {epoch + 1}/{num_epochs}, "
                   f"Train Loss: {epoch_train_loss:.4f}, "
                   f"Val Loss: {epoch_val_loss:.4f}, "
                   f"Val Accuracy: {val_accuracy:.2f}%, "
                   f"Epoch Time: {epoch_time:.2f}s")

        # Legacy experiment note retained during repository cleanup.
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_model_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1

        # Legacy experiment note retained during repository cleanup.
        if patience_counter >= early_stop_patience:
            tqdm.write(f"Early stopping triggered at epoch {epoch + 1}")
            break

    # Legacy experiment note retained during repository cleanup.
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        tqdm.write(f"Loaded best model with Val Accuracy: {best_val_acc:.2f}%")

    return train_losses, val_losses, val_accuracies


# Legacy experiment note retained during repository cleanup.
def compute_feature_statistics(model, dataloader, device='cpu', output_dir=None):
    if output_dir is None:
        raise ValueError("`output_dir` cannot be None. Please specify a valid directory.")
    # Legacy experiment note retained during repository cleanup.
    model.eval()
    feature_sums = []
    feature_squared_sums = []
    feature_counts = []
    feature_sparsities = []

    with torch.no_grad():
        for inputs, _ in tqdm(dataloader, desc="Computing Feature Statistics"):
            inputs = inputs.to(device)
            _, feature_maps = model(inputs)
            if not feature_sums:
                num_layers = len(feature_maps)
                feature_sums = [0.0] * num_layers
                feature_squared_sums = [0.0] * num_layers
                feature_counts = [0] * num_layers
                feature_sparsities = [0.0] * num_layers

            for i, feature in enumerate(feature_maps):
                batch_size, channels, height, width = feature.shape
                num_elements = batch_size * channels * height * width
                feature_data = feature.view(-1)
                feature_sums[i] += feature_data.sum().item()
                feature_squared_sums[i] += (feature_data ** 2).sum().item()
                feature_counts[i] += num_elements
                zero_count = (feature_data == 0).sum().item()
                feature_sparsities[i] += zero_count

    # Legacy experiment note retained during repository cleanup.
    feature_stats = []
    for i in range(len(feature_sums)):
        total_elements = feature_counts[i]
        mean = feature_sums[i] / total_elements
        mean_of_squares = feature_squared_sums[i] / total_elements
        std = (mean_of_squares - mean ** 2) ** 0.5
        sparsity = feature_sparsities[i] / total_elements
        feature_stats.append({'Layer': i + 1, 'Mean': mean, 'Std': std, 'Sparsity': sparsity})

    # Legacy experiment note retained during repository cleanup.
    import pandas as pd
    stats_df = pd.DataFrame(feature_stats)
    output_file = os.path.join(output_dir, "feature_statistics.csv")
    stats_df.to_csv(output_file, index=False)
    print(f"Feature statistics saved to {output_file}")

    # Legacy experiment note retained during repository cleanup.
    for metric in ['Mean', 'Std', 'Sparsity']:
        plt.figure(figsize=(10, 6))
        plt.plot(stats_df['Layer'], stats_df[metric], marker='o')
        plt.title(f'Feature {metric} Across Layers')
        plt.xlabel('Layer')
        plt.ylabel(metric)
        plt.grid(True)
        chart_file = os.path.join(output_dir, f'feature_{metric.lower()}_chart.png')
        plt.savefig(chart_file)
        plt.close()
        print(f"Feature {metric} chart saved to {chart_file}")


# Legacy experiment note retained during repository cleanup.
def visualize_feature_maps(model, input_tensor, device='cpu', output_dir=None, sample_id=0, category='unknown'):
    model.eval()
    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        _, feature_maps = model(input_tensor.unsqueeze(0))
        for i, feature in enumerate(feature_maps):
            feature = feature.cpu().squeeze(0)
            num_channels = feature.shape[0]
            rows = (num_channels // 8) + 1
            fig, axes = plt.subplots(rows, 8, figsize=(20, rows * 5))
            axes = axes.flatten()
            for j in range(num_channels):
                axes[j].imshow(feature[j], cmap='viridis')
                axes[j].set_title(f'Layer {i + 1} - Channel {j + 1}')
                axes[j].axis('off')
            for j in range(num_channels, len(axes)):
                axes[j].axis('off')
            plt.tight_layout()
            save_path = os.path.join(output_dir, f'{category}_feature_maps_layer{i + 1}_sample{sample_id}.png')
            plt.savefig(save_path)
            plt.close()
            print(f"Saved feature maps for Layer {i + 1} to {save_path}")


# Legacy experiment note retained during repository cleanup.
def analyze_kmeans(features, output_dir):
    print("\n--- KMeans Clustering on Feature Maps ---")
    for i, feature in enumerate(features):
        # Legacy experiment note retained during repository cleanup.
        feature_flat = feature.view(feature.size(0), feature.size(1), -1).cpu().detach().numpy()
        # Reshape to (channels, height * width)
        feature_flat = feature_flat.reshape(feature.size(1), -1)
        # Legacy experiment note retained during repository cleanup.
        kmeans = KMeans(n_clusters=3, random_state=42)
        cluster_labels = kmeans.fit_predict(feature_flat)
        # Legacy experiment note retained during repository cleanup.
        unique, counts = np.unique(cluster_labels, return_counts=True)
        cluster_counts = dict(zip(unique, counts))
        total = sum(counts)
        cluster_percentages = {k: f"{v} ({v / total * 100:.2f}%)" for k, v in cluster_counts.items()}
        print(f"Layer {i + 1} - Cluster Counts: {cluster_percentages}")

        # Legacy experiment note retained during repository cleanup.
        plt.figure(figsize=(10, 6))
        plt.hist(cluster_labels, bins=np.arange(4) - 0.5, rwidth=0.8, color='skyblue', edgecolor='black')
        plt.title(f"KMeans Clustering for Layer {i + 1}")
        plt.xlabel("Cluster Label")
        plt.ylabel("Frequency")
        plt.xticks([0, 1, 2])
        # Legacy experiment note retained during repository cleanup.
        save_path = os.path.join(output_dir, f'kmeans_layer{i + 1}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved KMeans clustering histogram for Layer {i + 1} to {save_path}")


# Legacy experiment note retained during repository cleanup.
def grad_cam(model, gradcam, input_tensor, target_label, device='cpu', output_dir=None, sample_id=0,
             category='unknown'):
    # Generate heatmap
    heatmaps = gradcam.generate_heatmap(input_tensor.unsqueeze(0).to(device), target_label)

    # Legacy experiment note retained during repository cleanup.
    fig, axes = plt.subplots(1, len(heatmaps), figsize=(20, 5))
    if len(heatmaps) == 1:
        axes = [axes]
    for ax, (name, heatmap) in zip(axes, heatmaps.items()):
        # Legacy experiment note retained during repository cleanup.
        input_image = input_tensor.cpu().permute(1, 2, 0).numpy()
        input_image = np.clip(input_image, 0, 1)
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = heatmap_color.astype(np.float32) / 255
        cam = heatmap_color + input_image
        cam = cam / np.max(cam) if np.max(cam) != 0 else cam

        ax.imshow(cam)
        ax.imshow(heatmap, cmap='jet', alpha=0.5)
        ax.set_title(f"Grad-CAM Layer {name}")
        ax.axis('off')
        # Legacy experiment note retained during repository cleanup.
        cbar = plt.colorbar(plt.cm.ScalarMappable(cmap='jet'), ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Heatmap Intensity')
    plt.tight_layout()
    # Legacy experiment note retained during repository cleanup.
    save_path = os.path.join(output_dir, f'gradcam_sample{sample_id}_{category}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Grad-CAM for Sample {sample_id} ({category}) to {save_path}")


# Legacy experiment note retained during repository cleanup.
def visualize_filters(model, output_dir=None):
    # Legacy experiment note retained during repository cleanup.
    layers = [
        'model.conv1',
        'model.layer1.0.conv1',
        'model.layer2.0.conv1',
        'model.layer3.0.conv1',
        'model.layer4.0.conv1'
    ]
    modules = dict(model.named_modules())

    for layer_name in layers:
        if layer_name not in modules:
            print(f"Layer {layer_name} not found in the model, skipping...")
            continue

        layer = modules[layer_name]
        if not hasattr(layer, "weight"):
            print(f"Layer {layer_name} does not have weights, skipping...")
            continue

        weights = layer.weight.data.cpu().numpy()

        # Legacy experiment note retained during repository cleanup.
        num_filters = weights.shape[0]
        rows = (num_filters // 8) + 1
        fig, axes = plt.subplots(rows, 8, figsize=(20, rows * 5))
        axes = axes.flatten()

        for i in range(num_filters):
            filt = weights[i]
            filt_mean = np.mean(filt, axis=0)
            axes[i].imshow(filt_mean, cmap='viridis')
            axes[i].set_title(f'Filter {i + 1}')
            axes[i].axis('off')

        for i in range(num_filters, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        save_path = os.path.join(output_dir, f'filters_{layer_name.replace(".", "_")}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved filter visualization for {layer_name} to {save_path}")


# Legacy experiment note retained during repository cleanup.
def activation_maximization(model, layer_name, filter_index, device='cpu', iterations=30, lr=0.1, output_dir=None):
    """
    Legacy workflow note preserved during cleanup.

    Args:
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
    """
    model.eval()
    model.to(device)

    # Legacy experiment note retained during repository cleanup.
    input_img = torch.randn(1, 3, 256, 256, requires_grad=True, device=device)

    # Legacy experiment note retained during repository cleanup.
    activations = []

    def hook_fn(module, input, output):
        activations.append(output)

    # Legacy experiment note retained during repository cleanup.
    target_layer = dict(model.named_modules())[layer_name]
    hook = target_layer.register_forward_hook(hook_fn)

    # Legacy experiment note retained during repository cleanup.
    optimizer = optim.Adam([input_img], lr=lr)

    for i in range(iterations):
        optimizer.zero_grad()
        output, _ = model(input_img)

        if len(activations) == 0:
            raise ValueError(f"No activations captured for layer {layer_name}.")

        # Legacy experiment note retained during repository cleanup.
        act = activations[-1]
        activation = act[:, filter_index, :, :]

        # Legacy experiment note retained during repository cleanup.
        tv_loss = torch.sum(torch.abs(input_img[:, :, :-1, :] - input_img[:, :, 1:, :])) + \
                  torch.sum(torch.abs(input_img[:, :, :, :-1] - input_img[:, :, :, 1:]))

        # Legacy experiment note retained during repository cleanup.
        loss = -activation.mean() + 0.0001 * tv_loss

        # Legacy experiment note retained during repository cleanup.
        loss.backward()
        optimizer.step()

        # Legacy experiment note retained during repository cleanup.
        input_img.data = torch.clamp(input_img.data, 0, 1)

        if (i + 1) % 5 == 0:
            print(f"Iteration {i + 1}/{iterations}, Loss: {loss.item():.4f}")

    # Legacy experiment note retained during repository cleanup.
    hook.remove()

    # Legacy experiment note retained during repository cleanup.
    img = input_img.detach().cpu().squeeze().permute(1, 2, 0).numpy()
    plt.imshow(img)
    plt.title(f'Activation Maximization for {layer_name} Filter {filter_index}')
    plt.axis('off')
    if output_dir:
        save_path = os.path.join(output_dir, f'activation_max_{layer_name.replace(".", "_")}_filter{filter_index}.png')
        plt.savefig(save_path)
        print(f"Saved Activation Maximization result for {layer_name} Filter {filter_index} to {save_path}")
    plt.close()


# Legacy experiment note retained during repository cleanup.
def saliency_map(model, input_tensor, target_label, device='cpu', output_dir=None, sample_id=1):
    """
    Legacy workflow note preserved during cleanup.

    Args:
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
    """
    model.eval()
    model.to(device)

    # Legacy experiment note retained during repository cleanup.
    input_tensor = input_tensor.unsqueeze(0).to(device).detach().requires_grad_(True)

    output, _ = model(input_tensor)
    loss = output[0, target_label]
    loss.backward()

    # Legacy experiment note retained during repository cleanup.
    saliency = input_tensor.grad.abs().squeeze().cpu().numpy()
    saliency = np.max(saliency, axis=0)

    # Legacy experiment note retained during repository cleanup.
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-10)

    # Legacy experiment note retained during repository cleanup.
    plt.figure(figsize=(6, 6))
    plt.imshow(saliency, cmap='hot')
    plt.title(f'Saliency Map Sample {sample_id}')
    plt.axis('off')
    plt.colorbar()
    # Legacy experiment note retained during repository cleanup.
    save_path = os.path.join(output_dir, f'saliency_map_sample{sample_id}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Saliency Map for Sample {sample_id} to {save_path}")


# Legacy experiment note retained during repository cleanup.
def visualize_feature_space(model, dataloader, device='cpu', method='tsne', output_dir=None):
    model.eval()
    model.to(device)
    features = []
    labels = []

    with torch.no_grad():
        for inputs, lbls in tqdm(dataloader, desc="Extracting Features"):
            inputs = inputs.to(device)
            outputs, feature_maps = model(inputs)
            # Legacy experiment note retained during repository cleanup.
            last_feature = feature_maps[-1].view(inputs.size(0), -1).cpu().numpy()
            features.append(last_feature)
            labels.append(lbls.numpy())

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    reducer = TSNE(n_components=2, random_state=42) if method == 'tsne' else PCA(n_components=2)
    reduced_features = reducer.fit_transform(features)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(reduced_features[:, 0], reduced_features[:, 1], c=labels, cmap='coolwarm', alpha=0.6)
    plt.title(f'{method.upper()} Visualization of Feature Space')
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.legend(*scatter.legend_elements(), title="Classes")
    save_path = os.path.join(output_dir, f'feature_space_{method}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Feature Space Visualization using {method.upper()} to {save_path}")


# Legacy experiment note retained during repository cleanup.
def analyze_filter_weights(model, layer_name, output_dir):
    """
    Legacy workflow note preserved during cleanup.

    Args:
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
    """
    import matplotlib.pyplot as plt

    layer = dict([*model.named_modules()])[layer_name]
    weights = layer.weight.data.cpu().numpy()

    # Legacy experiment note retained during repository cleanup.
    l1_norm = np.sum(np.abs(weights), axis=(1, 2, 3))
    l2_norm = np.sqrt(np.sum(weights ** 2, axis=(1, 2, 3)))

    # Legacy experiment note retained during repository cleanup.
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].hist(l1_norm, bins=30, color='skyblue', edgecolor='black')
    ax[0].set_title(f'L1 Norm of {layer_name}')
    ax[0].set_xlabel('L1 Norm')
    ax[0].set_ylabel('Frequency')

    ax[1].hist(l2_norm, bins=30, color='salmon', edgecolor='black')
    ax[1].set_title(f'L2 Norm of {layer_name}')
    ax[1].set_xlabel('L2 Norm')
    ax[1].set_ylabel('Frequency')

    plt.tight_layout()
    # Legacy experiment note retained during repository cleanup.
    save_path = os.path.join(output_dir, f'filter_weights_{layer_name}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Filter Weights Analysis for {layer_name} to {save_path}")


# Legacy experiment note retained during repository cleanup.
def frequency_analysis(model, dataloader, device='cpu', layer_name=None, sample_index=0, output_dir=None):
    """
    Legacy workflow note preserved during cleanup.

    Args:
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
        Legacy workflow note preserved during cleanup.
    """
    model.eval()
    model.to(device)

    if layer_name is None:
        print("No layer name provided for frequency analysis.")
        return

    with torch.no_grad():
        for batch_idx, (inputs, _) in enumerate(dataloader):
            if batch_idx > sample_index:
                break
            inputs = inputs.to(device)
            _, feature_maps = model(inputs)
            # Legacy experiment note retained during repository cleanup.
            target_layer = dict(model.named_modules())[layer_name]
            for name, module in model.named_modules():
                if module == target_layer:
                    feature = feature_maps[-1][0].cpu().numpy()
                    break
            else:
                print(f"Layer {layer_name} not found in the model.")
                return

            num_channels = feature.shape[0]
            rows = (num_channels // 8) + 1
            fig, axes = plt.subplots(rows, 8, figsize=(20, rows * 5))
            axes = axes.flatten()

            for c in range(num_channels):
                f = np.fft.fft2(feature[c])
                fshift = np.fft.fftshift(f)
                magnitude_spectrum = np.log1p(np.abs(fshift))
                axes[c].imshow(magnitude_spectrum, cmap='gray')
                axes[c].set_title(f'Channel {c + 1}')
                axes[c].axis('off')

            for c in range(num_channels, len(axes)):
                axes[c].axis('off')

            plt.tight_layout()
            save_path = os.path.join(output_dir, f'frequency_analysis_{layer_name.replace(".", "_")}_sample{sample_index}.png')
            plt.savefig(save_path)
            plt.close()
            print(f"Saved Frequency Analysis for {layer_name} to {save_path}")


# Legacy experiment note retained during repository cleanup.
def main():
    # Legacy experiment note retained during repository cleanup.
    try:
        script_name = os.path.splitext(os.path.basename(__file__))[0]
    except NameError:
        # Legacy experiment note retained during repository cleanup.
        script_name = "output"

    # Legacy experiment note retained during repository cleanup.
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{script_name}_{current_time}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created output directory: {output_dir}")

    base_path = r"C:\Users\devon\Desktop\machine\machine\11.20\10_4_24 40Au GM3 Schaffer BGC live cell"
    categories = ['positive', 'negative']
    data = []
    labels = []

    for i, category in enumerate(categories):
        print(f"Starting processing {category}...")
        category_data = process_folder(base_path, category, output_dir)
        if category_data is not None:
            data.append(category_data)
            labels.append(torch.full((category_data.size(0),), i, dtype=torch.long))
        else:
            print(f"No data found for category {category}.")
        print(f"Processing completed for {category}.")

    if not data:
        print("No data to process, exiting.")
        return

    inputs = torch.cat(data, 0)
    labels = torch.cat(labels, 0)

    # Legacy experiment note retained during repository cleanup.
    assert inputs.size(0) == labels.size(0), "Mismatch between inputs and labels"

    # Legacy experiment note retained during repository cleanup.
    torch.manual_seed(42)
    np.random.seed(42)

    # Legacy experiment note retained during repository cleanup.
    label_counts = Counter(labels.tolist())
    print(f"Label distribution: {label_counts}")

    # Legacy experiment note retained during repository cleanup.
    train_data, val_data, train_labels, val_labels = train_test_split(
        inputs, labels, test_size=0.5, stratify=labels, random_state=33
    )

    # Legacy experiment note retained during repository cleanup.
    batch_size = 32
    train_dataset = TensorDataset(train_data, train_labels)
    val_dataset = TensorDataset(val_data, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Legacy experiment note retained during repository cleanup.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransferResNet(num_classes=2, dropout_rate=0.5).to(device)

    # Legacy experiment note retained during repository cleanup.
    for name, param in model.model.named_parameters():
        if "fc" not in name:
            param.requires_grad = False

    # Legacy experiment note retained during repository cleanup.
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001, weight_decay=1e-4)

    # Legacy experiment note retained during repository cleanup.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    # Legacy experiment note retained during repository cleanup.
    target_layers = ['model.layer4']
    gradcam = GradCAM(model, target_layers, output_dir)

    print("Starting model training...")
    train_losses, val_losses, val_accuracies = train_model(
        model, criterion, optimizer, train_loader, val_loader, scheduler, num_epochs=20, device=device,
        output_dir=output_dir
    )
    print("Training completed.")
    print("-----------------------\n")

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Key Parameters ---")
    print(f"Model Architecture:\n{model}")
    print(f"Batch Size: {batch_size}")
    print(f"Learning Rate: {optimizer.param_groups[0]['lr']}")
    print(f"Number of Epochs: 20")
    print(f"Optimizer: {optimizer.__class__.__name__} with weight_decay={optimizer.param_groups[0]['weight_decay']}")
    print(f"Loss Function: {criterion.__class__.__name__}")
    print(f"Device: {device}")
    print(f"Test size: 0.5, Random state=33")
    print("-----------------------\n")

    # Legacy experiment note retained during repository cleanup.
    print("Computing feature statistics on the training data...")
    compute_feature_statistics(model, train_loader, device=device, output_dir=output_dir)


    # Legacy experiment note retained during repository cleanup.
    print("Computing feature statistics on the validation data...")
    compute_feature_statistics(model, val_loader, device=device, output_dir=output_dir)

    # Legacy experiment note retained during repository cleanup.
    print("Visualizing feature maps for a sample from the training data...")
    sample_input, sample_label = train_dataset[0]
    visualize_feature_maps(model, sample_input, device=device, output_dir=output_dir, sample_id=0)

    # Legacy experiment note retained during repository cleanup.
    print("Performing KMeans clustering on feature maps...")
    sample_batch, _ = next(iter(train_loader))
    _, sample_features = model(sample_batch.to(device))
    analyze_kmeans(sample_features, output_dir)

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Filter Visualization ---")
    visualize_filters(model, output_dir=output_dir)

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Filter Weights Analysis ---")
    analyze_filter_weights(model, 'model.layer4.0.conv1', output_dir)

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Activation Maximization ---")
    activation_maximization(
        model,
        'model.layer4.0.conv1',
        filter_index=0,
        device=device,
        iterations=30,
        lr=0.1,
        output_dir=output_dir
    )

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Saliency Map ---")
    saliency_map(model, sample_input, target_label=sample_label.item(), device=device, output_dir=output_dir,
                 sample_id=0)

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Feature Space Visualization ---")
    visualize_feature_space(model, train_loader, device=device, method='tsne', output_dir=output_dir)

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Frequency Analysis ---")
    frequency_analysis(model, train_loader, device=device, layer_name='model.layer4.0.conv1', sample_index=0, output_dir=output_dir)

    # Legacy experiment note retained during repository cleanup.
    print("\n--- Grad-CAM Visualization for Samples ---")
    num_samples = 3
    selected_indices = {
        'positive': [i for i in range(len(train_dataset)) if train_dataset[i][1].item() == 0][:num_samples],
        'negative': [i for i in range(len(train_dataset)) if train_dataset[i][1].item() == 1][:num_samples]
    }

    for category, indices in selected_indices.items():
        for idx in indices:
            sample_input, sample_label = train_dataset[idx]
            print(f"\nGrad-CAM for {'Positive' if category == 'positive' else 'Negative'} Sample {idx + 1}")
            grad_cam(model, gradcam, sample_input, target_label=sample_label.item(), device=device,
                     output_dir=output_dir, sample_id=idx + 1, category=category)

    gradcam.remove_hooks()

    # Legacy experiment note retained during repository cleanup.
    epochs = range(1, len(train_losses) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss', color=color)
    ax1.plot(epochs, train_losses, 'bo-', label='Training Loss')
    ax1.plot(epochs, val_losses, 'ro-', label='Validation Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()

    color = 'tab:green'
    ax2.set_ylabel('Validation Accuracy (%)', color=color)
    ax2.plot(epochs, val_accuracies, 'go-', label='Validation Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='upper right')

    plt.title('Training and Validation Loss with Validation Accuracy')
    # Legacy experiment note retained during repository cleanup.
    save_path = os.path.join(output_dir, 'training_validation_curve.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Training and Validation Curve to {save_path}")

    # Legacy experiment note retained during repository cleanup.
    gc.collect()

    # Legacy experiment note retained during repository cleanup.
    torch.save(model.state_dict(), os.path.join(output_dir, "transfer_resnet_best.pth"))
    print(f"Best model saved to {os.path.join(output_dir, 'transfer_resnet_best.pth')}")


if __name__ == "__main__":
    main()
