import torch
import torch.nn as nn


class BehaviorGroundLoss(nn.Module):
    """Combined loss: classification + concept supervision + adversarial."""

    def __init__(self, alpha=0.5, beta=0.3):
        super().__init__()
        self.classification_loss = nn.CrossEntropyLoss()
        self.concept_loss = nn.MSELoss()
        self.adversarial_loss = nn.MSELoss()
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits, labels, obj_concepts, obj_targets, subj_preds, subj_targets):
        """
        Args:
            logits: (batch, num_classes) — model SCD predictions
            labels: (batch,) — ground truth SCD labels
            obj_concepts: (batch, num_obj_concepts) — predicted objective concepts
            obj_targets: (batch, num_obj_concepts) — computed objective concept targets
            subj_preds: (batch, num_subj_concepts) — adversarial subjective predictions
            subj_targets: (batch, num_subj_concepts) — actual subjective feature means

        Returns:
            total_loss, dict of individual loss components
        """
        cls_loss = self.classification_loss(logits, labels)
        obj_loss = self.concept_loss(obj_concepts, obj_targets)
        adv_loss = self.adversarial_loss(subj_preds, subj_targets)

        total = cls_loss + self.alpha * obj_loss + self.beta * adv_loss

        components = {
            "classification": cls_loss.item(),
            "objective_concept": obj_loss.item(),
            "adversarial": adv_loss.item(),
            "total": total.item(),
        }
        return total, components
