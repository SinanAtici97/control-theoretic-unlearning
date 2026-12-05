import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import numpy as np
from tqdm import tqdm
import json
import torch.nn.functional as F

from model_and_utils import AerialVehicleCNN, AerialVehicleCNNDisentangled
from data_preparation import create_data_loaders, train_original_model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def compute_orthogonal_loss(model):
    weights = []
    for adapter in model.adapters:
        w = adapter[-1].weight
        weights.append(w.squeeze(0))
    weights = torch.stack(weights)
    gram = torch.mm(weights, weights.t())
    ortho_loss = torch.norm(gram - torch.eye(3).to(gram.device))
    return ortho_loss

def compute_contrastive_loss(features, labels, temperature=0.5):
    features = F.normalize(features, dim=1)

    similarity = torch.mm(features, features.t()) / temperature

    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.t()).float()
    mask.fill_diagonal_(0)

    pos_pairs = mask * similarity
    pos_pairs = torch.clamp(pos_pairs, -10, 10)

    pos_loss = -torch.logsumexp(pos_pairs, dim=1).mean() if mask.sum() > 0 else 0

    neg_mask = 1 - mask - torch.eye(mask.size(0)).to(mask.device)
    neg_sim = similarity * neg_mask
    neg_sim = torch.clamp(neg_sim, -10, 10)

    neg_loss = torch.logsumexp(neg_sim, dim=1).mean()

    loss = pos_loss + 0.5 * neg_loss

    return loss

def train_disentangled_model(config=None):
    if config is None:
        config = {
            'data_root': os.environ.get('REV_DATA_ROOT', './aerial_data_split'),
            'batch_size': 16,
            'learning_rate': 0.00005,
            'num_epochs': 30,
            'save_path': './saved_models',
            'lambda_orth': 0.0001,
            'lambda_cont': 0.001,
            'warmup_epochs': 5
        }

    print("="*70)
    print("STABLE DISENTANGLED MODEL TRAINING STARTED")
    print("="*70)

    os.makedirs(config['save_path'], exist_ok=True)

    print("\n1. Creating data loaders...")
    from data_preparation import create_data_loaders
    data_loaders = create_data_loaders(
        data_root=config['data_root'],
        class_to_forget='drone',
        forget_ratio=0.2,
        batch_size=config['batch_size']
    )

    print("\n2. Creating stable disentangled model architecture...")
    model = AerialVehicleCNNDisentangled(num_classes=3).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(),
                          lr=config['learning_rate'],
                          weight_decay=0.01)

    warmup_epochs = config.get('warmup_epochs', 5)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch) / float(max(1, warmup_epochs))
        return 0.5 ** (epoch // 10)

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_acc = 0
    best_model_state = None
    train_metrics = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'learning_rate': []}

    # Early stopping
    early_stopping_patience = 5  # stop after 5 epochs without improvement
    early_stopping_counter = 0
    min_delta = 0.001  # minimum improvement

    # best-checkpoint path
    best_model_path = os.path.join(config['save_path'], 'disentangled_model_best.pth')

    lambda_orth = config.get('lambda_orth', 0.0001)
    lambda_cont = config.get('lambda_cont', 0.001)

    print("\n3. Training stable disentangled model...")
    for epoch in range(config['num_epochs']):
        model.train()

        if epoch == 10:
            model.unfreeze_backbone_layers(2)
        elif epoch == 20:
            model.unfreeze_backbone_layers(4)

        train_loss = 0
        train_correct = 0
        train_total = 0

        for images, labels, _ in tqdm(data_loaders['full_train'], desc=f"Epoch {epoch+1}/{config['num_epochs']}"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits, features = model(images, return_features=True)

            ce_loss = criterion(logits, labels)

            orth_loss = compute_orthogonal_loss(model) * lambda_orth

            if epoch > 5:
                cont_loss = compute_contrastive_loss(features, labels) * lambda_cont
            else:
                cont_loss = 0

            loss = ce_loss + orth_loss + cont_loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(logits, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_acc = train_correct / train_total
        train_metrics['train_loss'].append(train_loss / train_total)
        train_metrics['train_acc'].append(train_acc)

        scheduler.step()

        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0

        with torch.no_grad():
            for images, labels, _ in data_loaders['val']:
                images, labels = images.to(device), labels.to(device)
                logits, _ = model(images, return_features=True)
                loss = criterion(logits, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = val_correct / val_total
        val_loss = val_loss / val_total
        train_metrics['val_loss'].append(val_loss)
        train_metrics['val_acc'].append(val_acc)
        train_metrics['learning_rate'].append(optimizer.param_groups[0]['lr'])

        # early-stopping check
        if val_acc > best_acc + min_delta:
            best_acc = val_acc
            best_model_state = model.state_dict().copy()
            early_stopping_counter = 0

            # save best checkpoint
            torch.save({
                'model_state_dict': best_model_state,
                'config': config,
                'val_accuracy': best_acc,
                'epoch': epoch + 1,
                'num_classes': 3
            }, best_model_path)

            print(f"  ✓ Saving best model with validation accuracy: {best_acc:.4f} (epoch {epoch+1})")
        else:
            early_stopping_counter += 1
            print(f"  No improvement for {early_stopping_counter} epoch(s). Best: {best_acc:.4f}")

        print(f"Epoch {epoch+1}: Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Best: {best_acc:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")

        # early-stopping check
        if early_stopping_counter >= early_stopping_patience:
            print(f"\nWARNING: Early stopping triggered at epoch {epoch+1}")
            print(f"   No improvement for {early_stopping_patience} consecutive epochs.")
            print(f"   Best validation accuracy: {best_acc:.4f}")
            break

        # stop at perfect validation accuracy
        if val_acc >= 0.9999:  # >= 99.99%
            print(f"\n✓ Perfect accuracy achieved: {val_acc:.4f}")
            print(f"  Stopping training at epoch {epoch+1}")
            break

    # restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\n✓ Loaded best model from epoch with validation accuracy: {best_acc:.4f}")
    else:
        print("\nWARNING: No best model found, using final model")

    print("\n4. Evaluating model...")
    model.eval()
    test_acc = 0
    test_total = 0
    with torch.no_grad():
        for images, labels, _ in data_loaders['test']:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            _, predicted = torch.max(logits, 1)
            test_total += labels.size(0)
            test_acc += (predicted == labels).sum().item()

    test_accuracy = test_acc/test_total
    print(f"Test accuracy: {test_accuracy:.4f}")

    print("\n5. Saving final model...")
    final_path = os.path.join(config['save_path'], 'disentangled_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'test_accuracy': test_accuracy,
        'val_accuracy': best_acc,
        'num_classes': 3,
        'train_metrics': train_metrics,
        'early_stopped_epoch': epoch + 1
    }, final_path)

    info_path = os.path.join(config['save_path'], 'disentangled_model_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"Stable Disentangled Model Information\n")
        f.write(f"=====================================\n")
        f.write(f"Training date: {np.datetime64('now')}\n")
        f.write(f"Test accuracy: {test_accuracy:.4f}\n")
        f.write(f"Best validation accuracy: {best_acc:.4f}\n")
        f.write(f"Number of classes: 3\n")
        f.write(f"Classes: ['airplane', 'drone', 'helicopter']\n")
        f.write(f"Architecture: ResNet18 with class adapters\n")
        f.write(f"Input size: 224x224\n")
        f.write(f"Trained epochs: {epoch+1}\n")
        f.write(f"Stopped at epoch: {epoch+1}\n")
        f.write(f"Early stopping: {'Yes' if early_stopping_counter >= early_stopping_patience else 'No'}\n")
        f.write(f"Learning rate: {config['learning_rate']}\n")
        f.write(f"Lambda orthogonal: {lambda_orth}\n")
        f.write(f"Lambda contrastive: {lambda_cont}\n")
        f.write(f"Warmup epochs: {warmup_epochs}\n")
        f.write(f"Model: AerialVehicleCNNDisentangled\n")

    metrics_path = os.path.join(config['save_path'], 'training_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(train_metrics, f, indent=2)

    print(f"\nModel saved to: {final_path}")
    print(f"Best model saved to: {best_model_path}")
    print(f"Model info saved to: {info_path}")
    print(f"Training metrics saved to: {metrics_path}")

    print("\n6. Model architecture:")
    print(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel size:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    print(f"\nTraining Summary:")
    print(f"  Best Validation Accuracy: {best_acc:.4%}")
    print(f"  Test Accuracy: {test_accuracy:.4%}")
    print(f"  Total Epochs Trained: {epoch+1}")
    print(f"  Early Stopped: {'Yes' if early_stopping_counter >= early_stopping_patience else 'No'}")

    return model, data_loaders, test_accuracy
def train_and_save_model(config=None):
    if config is None:
        config = {
            'data_root': os.environ.get('REV_DATA_ROOT', './aerial_data_split'),
            'batch_size': 32,
            'learning_rate': 0.001,
            'num_epochs': 20,
            'save_path': './saved_models'
        }

    print("="*70)
    print("MODEL TRAINING STARTED")
    print("="*70)

    os.makedirs(config['save_path'], exist_ok=True)

    print("\n1. Creating data loaders...")
    data_loaders = create_data_loaders(
        data_root=config['data_root'],
        class_to_forget='drone',
        forget_ratio=0.2,
        batch_size=config['batch_size']
    )

    print("\n2. Creating model architecture...")
    model_type = config.get('model_type', 'stable')

    if model_type == 'disentangled':
        return train_disentangled_model(config)

    model = AerialVehicleCNN(num_classes=3, use_pretrained=config.get('use_pretrained', True), model_type=model_type)

    print("\n3. Training model...")
    trained_model = train_original_model(
        model=model,
        train_loader=data_loaders['full_train'],
        val_loader=data_loaders['val'],
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate']
    )

    print("\n4. Evaluating model...")
    trained_model.eval()
    test_acc = 0
    test_total = 0
    with torch.no_grad():
        for images, labels, _ in data_loaders['test']:
            images, labels = images.to(device), labels.to(device)
            outputs = trained_model(images)
            _, predicted = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_acc += (predicted == labels).sum().item()

    test_accuracy = test_acc/test_total
    print(f"Test accuracy: {test_accuracy:.4f}")

    print("\n5. Saving model...")
    model_path = os.path.join(config['save_path'], 'trained_model.pth')
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'config': config,
        'test_accuracy': test_accuracy,
        'num_classes': 3,
        'use_pretrained': config.get('use_pretrained', True)
    }, model_path)

    state_dict_path = os.path.join(config['save_path'], 'model_state_dict.pth')
    torch.save(trained_model.state_dict(), state_dict_path)

    info_path = os.path.join(config['save_path'], 'model_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"Model Information\n")
        f.write(f"=================\n")
        f.write(f"Training date: {np.datetime64('now')}\n")
        f.write(f"Test accuracy: {test_accuracy:.4f}\n")
        f.write(f"Number of classes: 3\n")
        f.write(f"Classes: ['airplane', 'drone', 'helicopter']\n")
        f.write(f"Architecture: ResNet18-based\n")
        f.write(f"Input size: 224x224\n")
        f.write(f"Trained epochs: {config['num_epochs']}\n")
        f.write(f"Learning rate: {config['learning_rate']}\n")

    print(f"\nModel saved to: {model_path}")
    print(f"State dict saved to: {state_dict_path}")
    print(f"Model info saved to: {info_path}")

    print("\n6. Model architecture:")
    print(trained_model)

    total_params = sum(p.numel() for p in trained_model.parameters())
    trainable_params = sum(p.numel() for p in trained_model.parameters() if p.requires_grad)

    print(f"\nModel size:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    return trained_model, data_loaders, test_accuracy

def load_trained_model(model_path='./saved_models/trained_model.pth', device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading model from: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        config = checkpoint.get('config', {})
        model_type = config.get('model_type', 'stable')
        use_pretrained = checkpoint.get('use_pretrained', True)
        num_classes = checkpoint.get('num_classes', 3)

        print(f"Model type from checkpoint: {model_type}")

        if model_type == 'disentangled':
            model = AerialVehicleCNNDisentangled(num_classes=num_classes).to(device)
        else:
            model = AerialVehicleCNN(
                num_classes=num_classes,
                use_pretrained=use_pretrained,
                model_type=model_type
            ).to(device)

        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"Model loaded successfully!")
        print(f"Test accuracy from training: {checkpoint.get('test_accuracy', 'N/A')}")
        return model, config

    else:
        print("Loading only state dict, using default parameters...")

        model = AerialVehicleCNN(
            num_classes=3,
            use_pretrained=True,
            model_type='stable'
        ).to(device)

        model.load_state_dict(checkpoint)
        model.eval()
        print(f"Model loaded successfully!")
        return model, {}

def quick_test_model(model, test_loader, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels, _ in test_loader:
            images, labels = images.to(device), labels.to(device)
            if isinstance(model, AerialVehicleCNNDisentangled):
                outputs = model(images)
            else:
                outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f"Quick test accuracy: {accuracy:.4f}")
    return accuracy

if __name__ == "__main__":
    # Configuration of the original model used in the paper (disentangled adapter model, Section 3.2.3).
    config = {
        'data_root': os.environ.get('REV_DATA_ROOT', './aerial_data_split'),
        'save_path': './saved_models',
        'model_type': 'disentangled',
        'batch_size': 16,
        'learning_rate': 0.0005,
        'num_epochs': 8,
        'warmup_epochs': 3,
        'weight_decay': 0.01,
        'gradient_clip': 0.5,
        'use_pretrained': True,
        'lambda_orth': 0.0001,
        'lambda_cont': 0.001,
    }

    trained_model, data_loaders, test_accuracy = train_and_save_model(config)

    print("\n" + "="*70)
    print("MODEL LOADING TEST")
    print("="*70)

    loaded_model, loaded_config = load_trained_model(
        os.path.join(config['save_path'], 'disentangled_model_best.pth'))

    quick_test_model(loaded_model, data_loaders['test'], device)

    print("\n" + "="*70)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("="*70)