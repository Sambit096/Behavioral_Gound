import torch
import torch.nn as nn

from .acc_encoder import AccEncoder
from .ema_encoder import EMAEncoder
from .fusion import TwoTowerFusion
from .concept_bottleneck import ConceptBottleneck
from .classifier import SCDClassifier


class BehaviorGroundModel(nn.Module):
    """Full BehaviorGround pipeline: ACC encoder + EMA encoder + concept bottleneck + classifier."""

    def __init__(
        self,
        acc_input_dim=3,
        d_model=64,
        acc_nhead=4,
        acc_num_layers=4,
        ema_input_dim=6,
        d_ema=32,
        num_obj_concepts=3,
        num_subj_concepts=8,
        grl_lambda=1.0,
        num_classes=2,
    ):
        super().__init__()
        self.acc_encoder = AccEncoder(acc_input_dim, d_model, acc_nhead, acc_num_layers)
        self.ema_encoder = EMAEncoder(ema_input_dim, d_ema)
        self.fusion = TwoTowerFusion()
        self.concept_bottleneck = ConceptBottleneck(
            d_model + d_ema, num_obj_concepts, num_subj_concepts, grl_lambda,
        )
        self.classifier = SCDClassifier(num_obj_concepts, num_classes)

    def forward(self, acc_window, acc_mask, ema_daily):
        """
        Args:
            acc_window: (batch, seq_len, 3)
            acc_mask: (batch, seq_len)
            ema_daily: (batch, num_days, num_ema_features)

        Returns:
            logits: (batch, num_classes)
            obj_concepts: (batch, num_obj_concepts)
            subj_preds: (batch, num_subj_concepts)
        """
        acc_out = self.acc_encoder(acc_window, acc_mask)
        ema_out = self.ema_encoder(ema_daily)
        fused = self.fusion(acc_out, ema_out)
        obj_concepts, subj_preds = self.concept_bottleneck(fused)
        logits = self.classifier(obj_concepts)
        return logits, obj_concepts, subj_preds
