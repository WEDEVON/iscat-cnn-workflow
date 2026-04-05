import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from sklearn.model_selection import train_test_split
import imageio.v2 as imageio
import cv2
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import gc

def read_tiff_image(path):
    return imageio.imread(path)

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

def stack_images(img1, img2, img3):
    return np.stack([img1, img2, img3], axis=-1)

def convert_to_tensor(img_stack):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        # Data augmentation: Random horizontal flip (optional)
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    return transform(img_stack)

def process_folder(base_path, category):
    cam_folders = [os.path.join(base_path, category, f"cam {i}") for i in range(1, 4)]
    outputs = []
    stack_count = 0  # Counter to record the number of successfully stacked images

    # Check if all camera folders exist
    for folder in cam_folders:
        if not os.path.exists(folder):
            print(f"folder {folder} does not exist")
            return None

    # Get list of files from each camera folder
    cam_files_list = []
    for folder in cam_folders:
        files = sorted([f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith('.tif')])
        cam_files_list.append(files)

    # Find common files across all cameras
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
            outputs.append(img_tensor.unsqueeze(0))  # Add batch dimension
            stack_count += 1  # Successfully stacked one file
        else:
            print(f"Images for file {file} are incomplete.")

    # Print the number of successfully stacked files in the current category
    print(f"In category '{category}', successfully stacked {stack_count} files.")

    if outputs:
        return torch.cat(outputs, 0)
    else:
        return None

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Legacy experiment note retained during repository cleanup.
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Legacy experiment note retained during repository cleanup.
        # Legacy experiment note retained during repository cleanup.
        # Legacy experiment note retained during repository cleanup.
        # Legacy experiment note retained during repository cleanup.
        # Legacy experiment note retained during repository cleanup.
        # Legacy experiment note retained during repository cleanup.
        self.fc1 = nn.Linear(128 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # Output size: (N, 16, 128, 128)
        x = self.pool(self.relu(self.conv2(x)))  # Output size: (N, 32, 64, 64)
        x = self.pool(self.relu(self.conv3(x)))  # Output size: (N, 64, 32, 32)
        x = self.pool(self.relu(self.conv4(x)))  # Output size: (N, 128, 16, 16)
        x = x.view(-1, 128 * 16 * 16)            # Flatten to: (N, 128*16*16)
        x = self.relu(self.fc1(x))               # Fully connected layer, output: (N, 128)
        x = self.fc2(x)                           # Final output: (N, 2)
        return x

def train_model(model, criterion, optimizer, train_loader, val_loader, num_epochs=20, device='cpu', save_path='best_model.pth'):
    train_losses = []
    val_losses = []
    val_accuracies = []  # To store validation accuracy per epoch
    best_val_accuracy = 0.0  # Initialize best validation accuracy
    best_epoch = -1  # To track which epoch was the best

    for epoch in tqdm(range(num_epochs), desc="Training Epochs"):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            train_loss = criterion(outputs, labels)
            train_loss.backward()
            optimizer.step()

            running_loss += train_loss.item() * inputs.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        model.eval()
        val_running_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for val_inputs, val_labels in val_loader:
                val_inputs = val_inputs.to(device)
                val_labels = val_labels.to(device)

                val_outputs = model(val_inputs)
                val_loss = criterion(val_outputs, val_labels)
                val_running_loss += val_loss.item() * val_inputs.size(0)

                _, val_predicted = torch.max(val_outputs.data, 1)
                val_correct += (val_predicted == val_labels).sum().item()

        epoch_val_loss = val_running_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        val_accuracy = 100 * val_correct / len(val_loader.dataset)
        val_accuracies.append(val_accuracy)

        epoch_time = time.time() - start_time
        tqdm.write(f"Epoch {epoch+1}/{num_epochs}, "
                   f"Train Loss: {epoch_train_loss:.4f}, "
                   f"Val Loss: {epoch_val_loss:.4f}, "
                   f"Val Accuracy: {val_accuracy:.2f}%, "
                   f"Epoch Time: {epoch_time:.2f}s")

        # Check if this epoch has the best validation accuracy
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1
            # Save the best model
            torch.save(model.state_dict(), save_path)
            tqdm.write(f"--> Best model saved at epoch {best_epoch} with Val Accuracy: {best_val_accuracy:.2f}%")

    tqdm.write(f"\nTraining completed. Best Val Accuracy: {best_val_accuracy:.2f}% at epoch {best_epoch}.")

    return train_losses, val_losses, val_accuracies, best_val_accuracy, best_epoch

def main():
    base_path = r"C:\Users\devon\Desktop\machine\machine\11.20\10_4_24 40Au GM3 Schaffer BGC live cell"
    categories = ['positive', 'negative']
    data = []
    labels = []

    for i, category in enumerate(categories):
        print(f"Starting processing {category}...")
        category_data = process_folder(base_path, category)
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

    # Ensure data and labels match
    assert inputs.size(0) == labels.size(0), "Mismatch between inputs and labels"

    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Check label distribution
    from collections import Counter
    label_counts = Counter(labels.tolist())
    print(f"Label distribution: {label_counts}")

    # Splitting the data into training and validation sets
    train_data, val_data, train_labels, val_labels = train_test_split(
        inputs, labels, test_size=0.5, random_state=42, stratify=labels)

    # Create datasets and dataloaders
    batch_size = 32
    train_dataset = TensorDataset(train_data, train_labels)
    val_dataset = TensorDataset(val_data, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize the model
    model = SimpleCNN()

    # Define device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Move model to device
    model.to(device)

    # Define optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss()

    print("Starting model training...")
    train_losses, val_losses, val_accuracies, best_val_accuracy, best_epoch = train_model(
        model, criterion, optimizer, train_loader, val_loader, num_epochs=20, device=device, save_path='best_model.pth')
    print("Training completed.")
    print("-----------------------\n")
    # Print key parameters
    print("\n--- Key Parameters ---")
    print(f"Model Architecture:\n{model}")
    print(f"Batch Size: {batch_size}")
    print(f"Learning Rate: {optimizer.param_groups[0]['lr']}")
    print(f"Number of Epochs: 20")
    print(f"Optimizer: {optimizer.__class__.__name__}")
    print(f"Loss Function: {criterion.__class__.__name__}")
    print(f"Device: {device}")
    print(f"Test size: 0.5, random state=42")
    print(f"Best Val Accuracy: {best_val_accuracy:.2f}% at epoch {best_epoch}")
    print("-----------------------\n")

    # Plotting the training and validation loss along with validation accuracy
    epochs = range(1, len(train_losses) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss', color=color)
    ax1.plot(epochs, train_losses, 'bo-', label='Training Loss')
    ax1.plot(epochs, val_losses, 'ro-', label='Validation Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()  # Instantiate a second axes that shares the same x-axis

    color = 'tab:green'
    ax2.set_ylabel('Validation Accuracy (%)', color=color)  # we already handled the x-label with ax1
    ax2.plot(epochs, val_accuracies, 'go-', label='Validation Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='upper right')

    plt.title('Training and Validation Loss with Validation Accuracy')
    plt.show()

    gc.collect()

if __name__ == "__main__":
    main()
