import torch
import torch.nn as nn
from typing import List

from .fid_oracle import FIDOracleVerifier


class NaiveVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.verifier = nn.Identity()

    def select_best(self, images: List[torch.Tensor], target_class=None, log_scores=False):
        return 0


__all__ = ["NaiveVerifier", "FIDOracleVerifier"]
