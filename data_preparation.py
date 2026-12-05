import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import random
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix
from typing import Dict, Tuple, List, Any

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

class AerialVehicleDataset(Dataset):
    def __init__(self, root_dir: str, transform=None,
                 class_to_forget: str = None,
                 forget_ratio: float = 0.2,
                 mode: str = 'train'):

        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        self.classes = ['airplane', 'drone', 'helicopter']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        self.samples = []
        self.labels = []
        self.metadata = []

        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: Directory not found: {class_dir}")
                continue

            class_idx = self.class_to_idx[class_name]
            image_files = [f for f in os.listdir(class_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

            for img_file in image_files:
                img_path = os.path.join(class_dir, img_file)
                self.samples.append(img_path)
                self.labels.append(class_idx)
                self.metadata.append({
                    'class_name': class_name,
                    'img_name': img_file,
                    'path': img_path,
                    'class_idx': class_idx
                })

        self.forget_indices = []
        if class_to_forget is not None and mode == 'train':
            self._mark_forget_samples(class_to_forget, forget_ratio)

        print(f"Loaded {len(self)} samples from {root_dir}")
        print(f"Class distribution: {self.get_class_distribution()}")

    def _mark_forget_samples(self, class_to_forget: str, forget_ratio: float):
        class_indices = [i for i, meta in enumerate(self.metadata)
                        if meta['class_name'] == class_to_forget]

        if len(class_indices) == 0:
            print(f"Warning: class '{class_to_forget}' not found.")
            return

        num_forget = max(1, int(len(class_indices) * forget_ratio))
        self.forget_indices = random.sample(class_indices, num_forget)

        for idx in self.forget_indices:
            self.metadata[idx]['is_forget'] = True

        print(f"Check: {len(self.forget_indices)} samples of class '{class_to_forget}' marked as forget.")

    def get_class_distribution(self):
        from collections import Counter
        counts = Counter(self.labels)
        return {self.idx_to_class[idx]: counts.get(idx, 0) for idx in range(len(self.classes))}

    def get_forget_indices(self):
        return self.forget_indices or []

    def get_retain_indices(self):
        return [i for i in range(len(self)) if i not in self.forget_indices]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        meta = self.metadata[idx]

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error: Could not load image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='red')

        if self.transform:
            image = self.transform(image)

        safe_metadata = {
            'class_name': meta['class_name'],
            'img_name': meta['img_name'],
            'path': meta['path'],
            'class_idx': meta['class_idx'],
            'is_forget': meta.get('is_forget', False)
        }

        return image, label, safe_metadata

def create_data_loaders(data_root: str,
                       class_to_forget: str = 'drone',
                       forget_ratio: float = 0.2,
                       batch_size: int = 32) -> Dict[str, DataLoader]:

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = AerialVehicleDataset(
        root_dir=os.path.join(data_root, 'train'),
        transform=train_transform,
        class_to_forget=class_to_forget,
        forget_ratio=forget_ratio,
        mode='train'
    )

    val_dataset = AerialVehicleDataset(
        root_dir=os.path.join(data_root, 'val'),
        transform=test_transform,
        mode='val'
    )

    test_dataset = AerialVehicleDataset(
        root_dir=os.path.join(data_root, 'test'),
        transform=test_transform,
        mode='test'
    )

    forget_indices = train_dataset.get_forget_indices()
    retain_indices = train_dataset.get_retain_indices()

    print(f"[INFO] Total train samples  : {len(train_dataset)}")
    print(f"[INFO] Forget samples count : {len(forget_indices)}")
    print(f"[INFO] Retain samples count : {len(retain_indices)}")

    if len(forget_indices) == 0:
        print("Forget set is empty! Forcing at least 1 sample into the forget set.")
        forget_indices = [0]
        retain_indices = [i for i in range(len(train_dataset)) if i != 0]

    if len(retain_indices) == 0:
        print("Retain set is empty! Using all data as retain.")
        retain_indices = list(range(len(train_dataset)))
        forget_indices = []

    retain_dataset = Subset(train_dataset, retain_indices)
    forget_dataset = Subset(train_dataset, forget_indices)

    num_workers = int(os.environ.get('NUM_WORKERS', '3' if os.name == 'nt' else '4'))
    pin_memory = False  # pinned memory disabled (high RAM use on Windows)

    retain_batch = min(batch_size, max(1, len(retain_dataset)))
    forget_batch = min(batch_size, max(1, len(forget_dataset)))

    retain_loader = DataLoader(
        retain_dataset,
        batch_size=retain_batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(2 if num_workers > 0 else None),
        drop_last=False
    )

    forget_loader = DataLoader(
        forget_dataset,
        batch_size=forget_batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(2 if num_workers > 0 else None),
        drop_last=False
    )

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(2 if num_workers > 0 else None))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(2 if num_workers > 0 else None))
    full_train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                 num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(2 if num_workers > 0 else None))

    print(f"\nDataLoader Statistics:")
    print(f"  Retain  -> {len(retain_dataset)} samples, batch_size={retain_batch}")
    print(f"  Forget  -> {len(forget_dataset)} samples, batch_size={forget_batch}")
    print(f"  Val     -> {len(val_dataset)} samples")
    print(f"  Test    -> {len(test_dataset)} samples")
    print(f"  Workers -> {num_workers} {'(Windows safe mode)' if os.name=='nt' else '(normal mode)'}")

    return {
        'retain': retain_loader,
        'forget': forget_loader,
        'val': val_loader,
        'test': test_loader,
        'full_train': full_train_loader
    }

def train_original_model(model: nn.Module,
                        train_loader: DataLoader,
                        val_loader: DataLoader,
                        num_epochs: int = 20,
                        learning_rate: float = 0.001,
                        device: torch.device = None) -> nn.Module:

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print("Training Original Model")
    print(f"{'='*60}")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.5)

    best_acc = 0.0
    best_model_state = None

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_loss = train_loss / train_total
        train_acc = train_correct / train_total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels, _ in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total

        scheduler.step(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = {k: v.clone().detach().cpu()
                              for k, v in model.state_dict().items()}

        print(f"Epoch {epoch+1}: "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
              f"Best Val Acc: {best_acc:.4f}")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    print(f"\nOriginal model training completed. Best validation accuracy: {best_acc:.4f}")

    return model
