import os
import random
import numpy as np
import torch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from typing import Tuple
from collections import defaultdict
from sklearn.metrics import f1_score
from torch.utils.tensorboard import SummaryWriter
from time import perf_counter

SEED = 42

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

def sample_balanced_indices(dataset, per_class, batch_size, num_classes=10):
    indices_by_class = defaultdict(list)
    for idx in range(len(dataset)):
        _, target = dataset[idx]
        if len(indices_by_class[target]) < per_class:
            indices_by_class[target].append(idx)
        # Early stop if all classes reached quota
        if len(indices_by_class) == num_classes and all(len(v) >= per_class for v in indices_by_class.values()):
            break

    balanced_indices = []
    for c in range(num_classes):
        if len(indices_by_class[c]) < per_class:
            raise ValueError(f"Class {c} has only {len(indices_by_class[c])} samples available.")
        balanced_indices.extend(indices_by_class[c])

    subset = torch.utils.data.Subset(dataset, balanced_indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
    return loader

set_seed(SEED)

cinic_directory = "/content/drive/MyDrive/cinic10" #gdrive_path to dataset
os.makedirs(cinic_directory, exist_ok=True)
cinic_mean = [0.47889522, 0.47227842, 0.43047404]
cinic_std = [0.24205776, 0.23828046, 0.25874835]
cinic_train_dataset = torchvision.datasets.ImageFolder(
    cinic_directory + '/train',
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=cinic_mean, std=cinic_std)
    ])
)
cinic_valid_dataset = torchvision.datasets.ImageFolder(
    cinic_directory + '/valid',
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=cinic_mean, std=cinic_std)
    ])
)
cinic_test_dataset = torchvision.datasets.ImageFolder(
    cinic_directory + '/test',
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=cinic_mean, std=cinic_std)
    ])
)

train_loader=DataLoader(
        cinic_train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )
valid_loader = sample_balanced_indices(cinic_test_dataset, 128, 1000) #sample 1000 images from each class for validation
test_loader = DataLoader(
    cinic_test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),
)

class CNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        # Convolutional layers
        self.conv_layers = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x32 -> 16x16
            
            # Conv Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x16 -> 8x8
            
            # Conv Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x8 -> 4x4
            
            # Conv Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 4x4 -> 2x2
        )
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 2 * 2, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc_layers(x)
        return x

# Initialize CNN model
model = CNN(num_classes=10)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True) 

writer = SummaryWriter(log_dir=cinic_directory)
def train(model, dataloader, optimizer, criterion, device) -> Tuple[float, float]:
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for images, targets in dataloader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(images)            
        loss = criterion(logits, targets)   
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_samples += targets.size(0)
            total_loss += loss.item() * targets.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc

def evaluate(model, dataloader, criterion, device) -> Tuple[float, float, float, float]:
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, targets in dataloader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)        
            loss = criterion(logits, targets)
            preds = logits.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_samples += targets.size(0)
            total_loss += loss.item() * targets.size(0)
            all_preds.append(preds.detach().cpu())
            all_targets.append(targets.detach().cpu())

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)

    if total_samples == 0:
        return avg_loss, avg_acc, 0.0, 0.0

    y_true = torch.cat(all_targets, dim=0).numpy()
    y_pred = torch.cat(all_preds, dim=0).numpy()

    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)


    return avg_loss, avg_acc, float(macro_f1)

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            
        return self.early_stop

best_val_acc = -1.0
early_stopping = EarlyStopping(patience=7, min_delta=0.001)
epochs = 30
total_start = perf_counter()

for epoch in range(1, epochs + 1):
    epoch_start = perf_counter()
    train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
    epoch_sec = perf_counter() - epoch_start
    writer.add_scalar("time/epoch_seconds", epoch_sec, epoch)
    writer.add_scalar("time/elapsed_seconds", perf_counter() - total_start, epoch)
    val_loss, val_acc, val_f1 = evaluate(model, valid_loader, criterion, device)
    # Step scheduler
    scheduler.step(val_acc)
    current_lr = optimizer.param_groups[0]['lr']
    writer.add_scalar("loss/train", train_loss, epoch)
    writer.add_scalar("acc/train", train_acc, epoch)
    writer.add_scalar("loss/val", val_loss, epoch)
    writer.add_scalar("acc/val", val_acc, epoch)
    writer.add_scalar("f1/val", val_f1, epoch)
    writer.add_scalar("lr", current_lr, epoch)
    writer.flush()    
    print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} acc={train_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_macro_f1': val_f1,
        }, f'{cinic_directory}/cnn_train_best.pt')

    # Early stopping
    if early_stopping(val_loss):
        print(f"\nEarly stopping triggered at epoch {epoch}")
        break

# Evaluation on test set
_, test_acc, test_f1 = evaluate(model, test_loader, criterion, device)
print(f"acc={test_acc:.4f} f1={test_f1:.4f}")
writer.add_scalar("acc/test", test_acc, epoch)
writer.add_scalar("f1/test", test_f1, epoch)
writer.flush()
writer.close()