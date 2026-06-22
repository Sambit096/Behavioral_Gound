import torch
import torch.nn as nn

from .grl import GradientReversalLayer


class ConceptBottleneck(nn.Module):
    """Concept bottleneck with objective head and adversarial subjective head."""

    def __init__(self, input_dim, num_obj_concepts=3, num_subj_concepts=8, grl_lambda=1.0):
        super().__init__()

        self.objective_head = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, num_obj_concepts),
        )

        self.grl = GradientReversalLayer(lambda_=grl_lambda)
        self.subjective_head = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, num_subj_concepts),
        )

    def forward(self, fused):
        """
        Args:
            fused: (batch, input_dim) — concatenated encoder outputs

        Returns:
            obj_concepts: (batch, num_obj_concepts) — fed to classifier
            subj_preds: (batch, num_subj_concepts) — adversarial predictions (loss only)
        """
        obj_concepts = self.objective_head(fused)
        subj_preds = self.subjective_head(self.grl(fused))
        return obj_concepts, subj_preds
