import torch.nn as nn


class SCDClassifier(nn.Module):
    """Final SCD classifier operating on objective concept vectors."""

    def __init__(self, num_concepts=3, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_concepts, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, num_classes),
        )

    def forward(self, obj_concepts):
        """
        Args:
            obj_concepts: (batch, num_concepts)

        Returns:
            (batch, num_classes) — logits
        """
        return self.net(obj_concepts)
