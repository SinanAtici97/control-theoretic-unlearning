import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from dataclasses import dataclass
import numpy as np
from typing import Tuple, Dict, Any, Optional
import torch.nn.functional as F

class DebugCNN(nn.Module):
    def __init__(self, num_classes: int = 3):
        super(DebugCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(16, num_classes)
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x

class StableResNet18(nn.Module):
    def __init__(self, num_classes: int = 3, freeze_backbone: bool = True):
        super(StableResNet18, self).__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        num_features = self.backbone.fc.in_features
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
        self._initialize_fc_weights()

    def _initialize_fc_weights(self):
        for m in self.backbone.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class AerialVehicleCNN(nn.Module):
    def __init__(self, num_classes: int = 3, use_pretrained: bool = True,
                 model_type: str = 'stable'):
        super(AerialVehicleCNN, self).__init__()
        if model_type == 'debug':
            self.model = DebugCNN(num_classes=num_classes)
            self.use_pretrained = False
        elif model_type == 'stable' and use_pretrained:
            self.model = StableResNet18(num_classes=num_classes, freeze_backbone=True)
            self.use_pretrained = True
        elif model_type == 'custom':
            self.model = self._build_custom_cnn(num_classes)
            self.use_pretrained = False
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
        self.num_classes = num_classes
        self.model_type = model_type

    def _build_custom_cnn(self, num_classes: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def unfreeze_backbone(self, unfreeze_layers: int = 2):
        if self.model_type == 'stable' and hasattr(self.model, 'backbone'):
            layers = list(self.model.backbone.children())
            for layer in layers[-unfreeze_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

class AerialVehicleCNNDisentangled(nn.Module):
    """Frozen ResNet-18 backbone with a main classifier and one adapter per class."""
    def __init__(self, num_classes=3):
        super(AerialVehicleCNNDisentangled, self).__init__()
        self.num_classes = num_classes

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])

        for param in self.features.parameters():
            param.requires_grad = False

        self.main_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1, bias=False)
            ) for _ in range(num_classes)
        ])

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, return_features=False):
        features = self.features(x)
        features = torch.flatten(features, 1)

        features = F.normalize(features, dim=1)

        main_logits = self.main_classifier(features)

        adapter_logits = torch.zeros(x.size(0), self.num_classes, device=x.device)
        for i, adapter in enumerate(self.adapters):
            adapter_logits[:, i] = adapter(features).squeeze()

        combined_logits = main_logits + 0.1 * adapter_logits

        if return_features:
            return combined_logits, features
        else:
            return combined_logits

    def unfreeze_backbone_layers(self, num_layers=4):
        children = list(self.features.children())
        for child in children[-num_layers:]:
            for param in child.parameters():
                param.requires_grad = True

class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001,
                 restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_loss = None
        self.best_model_state = None
        self.early_stop = False

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = {k: v.clone().detach().cpu()
                                     for k, v in model.state_dict().items()}
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_model_state = {k: v.clone().detach().cpu()
                                     for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def restore(self, model: nn.Module):
        if self.restore_best_weights and self.best_model_state:
            model.load_state_dict(self.best_model_state)

class ModelStabilityChecker:
    @staticmethod
    def check_model(model: nn.Module, device: torch.device,
                    verbose: bool = True) -> bool:
        model.eval()
        issues = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                if torch.isnan(param).any():
                    issues.append(f"{name}: NaN detected in parameters")
                if torch.isinf(param).any():
                    issues.append(f"{name}: Inf detected in parameters")
                param_max = param.data.abs().max().item()
                if param_max > 1000:
                    issues.append(f"{name}: Large parameter values (max={param_max:.2f})")
        if verbose:
            if issues:
                print("Model stability issues:")
                for issue in issues:
                    print(f"  - {issue}")
                return False
            else:
                print("✓ Model parameters are stable")
                return True
        return len(issues) == 0

    @staticmethod
    def check_forward_pass(model: nn.Module, device: torch.device,
                           batch_size: int = 2) -> bool:
        model.eval()
        try:
            test_input = torch.randn(batch_size, 3, 224, 224).to(device)
            with torch.no_grad():
                output = model(test_input)
                if isinstance(output, tuple):
                    output = output[0]
            if torch.isnan(output).any():
                print("FAILED: NaN detected in forward pass output")
                return False
            if torch.isinf(output).any():
                print("FAILED: Inf detected in forward pass output")
                return False
            print(f"✓ Forward pass test passed")
            print(f"  Output shape: {output.shape}")
            print(f"  Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
            return True
        except Exception as e:
            print(f"FAILED: Forward pass test failed: {e}")
            return False

    @staticmethod
    def get_recommended_learning_rate(model: nn.Module) -> float:
        total_params = sum(p.numel() for p in model.parameters())
        if total_params > 10_000_000:
            return 0.0001
        elif total_params > 1_000_000:
            return 0.0005
        elif total_params > 100_000:
            return 0.001
        else:
            return 0.005

def create_model(model_type: str = 'stable', num_classes: int = 3,
                 device: Optional[torch.device] = None) -> nn.Module:
    if model_type == 'debug':
        model = DebugCNN(num_classes=num_classes)
    elif model_type == 'stable':
        model = StableResNet18(num_classes=num_classes, freeze_backbone=True)
    elif model_type == 'custom':
        model = AerialVehicleCNN(num_classes=num_classes, use_pretrained=False,
                                 model_type='custom')
    elif model_type == 'disentangled':
        model = AerialVehicleCNNDisentangled(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    if device:
        model = model.to(device)
    print(f"Created {model_type} model with "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")
    if device and hasattr(model, 'model'):
        ModelStabilityChecker.check_model(model.model, device)
    elif device:
        ModelStabilityChecker.check_model(model, device)
    return model