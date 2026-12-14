"""Small CNN proposal model for ordered BUILD/DOWNGRADE/QUICK actions."""

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from .ppo_v3_arch import make_small_net

BOARD_SIDE = 19
CELLS = BOARD_SIDE ** 2
SEQUENCES = ((),) + tuple(seq for n in (1, 2, 3) for seq in product(range(3), repeat=n))
OTHER = len(SEQUENCES)
NUM_LABELS = OTHER + 1


class ExpertTowerGroups(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = make_small_net(dropout=0.0)
        self.order = nn.Sequential(nn.Linear(74, 64), nn.ReLU(), nn.Linear(64, NUM_LABELS))
        self.sequence_context = nn.Embedding(NUM_LABELS, 16)
        self.position_context = nn.Linear(42 + 16 + 3, 16)
        self.position = nn.Sequential(nn.Conv2d(50, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 3, 1))
        self.register_buffer("first_channel", torch.tensor([3] + [s[0] for s in SEQUENCES[1:]] + [3]))
        self.register_buffer("is_group", torch.tensor([len(s) > 1 for s in SEQUENCES] + [False]))

    def encode(self, board, stats, root_mask):
        features = self.backbone.body(board)
        logits = self.order(torch.cat((features.mean(dim=(2, 3)), stats), dim=1))
        available = root_mask.flatten(2).any(dim=2)
        unmasked = torch.ones_like(available[:, :1])
        legal = torch.cat((available, unmasked), dim=1)[:, self.first_channel]
        return features, logits.masked_fill(~legal, -torch.inf)

    def position_logits(self, features, stats, sequence, prefix, step):
        """Output all three position channels given zero to two prefix cells."""
        height, width = features.shape[-2:]
        context = torch.cat((stats, self.sequence_context(sequence),
                             F.one_hot(torch.full_like(sequence, step), 3).float()), dim=1)
        global_map = self.position_context(context)[:, :, None, None].expand(-1, -1, height, width)
        prefix_map = F.one_hot(prefix, CELLS + 1)[..., :CELLS].reshape(-1, 2, height, width)
        return self.position(torch.cat((features, global_map, prefix_map.to(features.dtype)), dim=1))
