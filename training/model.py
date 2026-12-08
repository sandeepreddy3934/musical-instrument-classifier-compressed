import os
import torch
import torch.nn as nn
from torchvision import models

class MusicalInstrumentClassifier(nn.Module):
    """
    Deep Learning Transfer Learning model for Musical Instrument Classification.
    Utilizes MobileNetV2 backbone for lightweight, high-accuracy computer vision feature extraction,
    with custom dropout and classification projection layers tailored to detected instrument classes.
    """
    def __init__(self, num_classes=30, pretrained_weights_path=None, freeze_backbone=True):
        super().__init__()
        self.num_classes = num_classes

        # Initialize base MobileNetV2
        self.backbone = models.mobilenet_v2()

        # Load offline pretrained weights if available
        if pretrained_weights_path and os.path.exists(pretrained_weights_path):
            try:
                state = torch.load(pretrained_weights_path, map_location="cpu")
                self.backbone.load_state_dict(state)
                print(f"[Model] Pretrained weights loaded from {pretrained_weights_path}")
            except Exception as e:
                print(f"[Model] Warning: Could not load pretrained weights: {e}")
        else:
            print("[Model] Initialized without offline pretrained weights")

        # Freeze feature extractor layers if requested (accelerates training on CPU while preserving feature quality)
        if freeze_backbone:
            for param in self.backbone.features.parameters():
                param.requires_grad = False
            # Unfreeze top inverted residual blocks (features[17] and features[18]) for task-specific feature tuning
            for param in self.backbone.features[17:].parameters():
                param.requires_grad = True

        # Custom high-capacity classification head
        in_features = self.backbone.last_channel  # 1280
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_features, 384),
            nn.BatchNorm1d(384),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(384, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

    def unfreeze_all(self):
        """Unfreezes all layers for fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True

def build_model(num_classes, pretrained_weights_path=None, freeze_backbone=True, device="cpu"):
    """
    Factory function to construct model and move to appropriate device.
    """
    model = MusicalInstrumentClassifier(
        num_classes=num_classes,
        pretrained_weights_path=pretrained_weights_path,
        freeze_backbone=freeze_backbone
    )
    return model.to(device)
