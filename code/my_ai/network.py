"""Neural network model for Ant-Game AI.

Architecture (AlphaZero-style):
  board(28,19,19) → Conv7×7 + ResBlock×6 → spatial_feat(64,19,19)
      ├── Conv1×1, 64→23 → action_map(23,19,19)
      └── GAP → board_emb(64)
  stats(~22) → MLP → stats_emb(64)
  state_emb = concat(board_emb, stats_emb) = 128
      ├── Value Head → scalar (bare linear)
      └── Policy Head → 3 × 23 class logits
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def _spatial_masks() -> dict:
    """Fixed 19×19 masks for the value head's pooling variants.

    The map is a hexagon (radius 9 around (9,9)): 271 cells, of which 90 are
    VOID and 240 are legally usable (VALID_CELLS = paths + highlands + bases).
    The plain global average averages over all 361 grid cells, i.e. ~1/3 of the
    signal is dead space — the masked variants only pool over legal cells.
    """
    import torch
    mask = torch.zeros(19, 19)
    try:
        from SDK.utils.constants import VALID_CELLS
        for (x, y) in VALID_CELLS:
            mask[x, y] = 1.0
    except Exception:
        mask[:] = 1.0  # fall back to "everything valid"
    reg = {}
    for name, sel in (
        ("left", lambda x: x < 10),
        ("right", lambda x: x >= 10),
    ):
        m = torch.zeros(19, 19)
        m[(mask > 0) & torch.tensor([[sel(x) for _ in range(19)] for x in range(19)])] = 1.0
        reg[name] = m
    grid = torch.zeros(4, 4, 19, 19)
    for i in range(4):
        for j in range(4):
            lo_x, hi_x = i * 5, (i + 1) * 5
            lo_y, hi_y = j * 5, (j + 1) * 5
            g = torch.zeros(19, 19)
            g[lo_x:hi_x, lo_y:hi_y] = 1.0
            grid[i, j] = g * mask
    return {"mask": mask, "region": reg, "grid": grid}


_MASKS = None


def masks() -> dict:
    global _MASKS
    if _MASKS is None:
        _MASKS = _spatial_masks()
    return _MASKS


def _masked_mean(feat, mask):
    m = mask.to(feat.device).unsqueeze(0).unsqueeze(0)
    return (feat * m).sum(dim=[2, 3]) / m.sum().clamp(min=1.0)


def _make_norm(channels: int, no_bn: bool, gn: bool, gn_groups: int) -> nn.Module:
    """Normalization used after each conv.

    Priority: ``gn`` > ``no_bn`` > BatchNorm.
      gn=True      → GroupNorm (per-sample stats, no running buffers → train==eval)
      no_bn=True   → Identity (no normalization; activation scale uncontrolled)
      otherwise    → BatchNorm2d (running stats → train/eval can diverge)
    """
    if gn:
        return nn.GroupNorm(gn_groups, channels)
    if no_bn:
        return nn.Identity()
    return nn.BatchNorm2d(channels)


def _conv_bias(no_bn: bool, gn: bool) -> bool:
    """Conv bias is only used when there is no normalization layer at all
    (a norm layer's beta already provides the bias)."""
    return bool(no_bn) and not bool(gn)


class ResBlock(nn.Module):
    """Residual block with two Conv3×3 layers."""

    def __init__(self, channels: int, no_bn: bool = False,
                 gn: bool = False, gn_groups: int = 8):
        super().__init__()
        bias = _conv_bias(no_bn, gn)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=bias)
        self.bn1 = _make_norm(channels, no_bn, gn, gn_groups)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=bias)
        self.bn2 = _make_norm(channels, no_bn, gn, gn_groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x += residual
        x = F.relu(x)
        return x


def stats_dim_from_env() -> int:
    """Stats-vector width implied by the encoder switches.

    Base = 42 (the SDK's ``encode_stats`` width).  When ``AZAI_FEAT_FIREABLE`` is
    on, our wrapper ``my_ai.fireable_features.FeatureExtractor`` appends 24
    fireable dims ⇒ 66 (``docs/fireable_features_20261107.md``).  Off = 42,
    bit-identical to the incumbent nets.
    """
    try:
        from my_ai.fireable_features import fireable_extra_dim
        return 42 + int(fireable_extra_dim())
    except Exception:  # pragma: no cover — my_ai/SDK not importable
        return 42


class AntWarNetwork(nn.Module):
    """Full neural network for Ant-Game.

    NUM_CLASSES = 24:
      0-15  → tower actions (build/upgrade/downgrade)
      16    → downgrade tower
      17-20 → super weapons
      21-22 → base upgrades
      23    → HOLD (do nothing this turn)

    ``num_heads`` controls how many policy heads are created (default 3).
    The forward method produces ``head1_logits, ..., headN_logits``.

    ``stats_dim`` overrides the stats width (default: :func:`stats_dim_from_env`,
    i.e. 42, or 66 with ``AZAI_FEAT_FIREABLE`` on).  Old checkpoints stay
    42-wide and load unchanged when the switch is off.
    """

    NUM_CLASSES = 24  # 0-22 action classes + 23 = HOLD
    BOARD_CHANNELS = 28
    BOARD_SIZE = 19
    STATS_DIM = 42

    def __init__(self, num_resblocks: int = 6, num_heads: int = 3,
                 latent_dim: int = 64, no_bn: bool = False,
                 gn: bool = False, gn_groups: int = 8,
                 value_pool: str = "gap",
                 stats_dim: int | None = None):
        super().__init__()
        # instance attribute shadows the class default when a ckpt/experiment
        # asks for a different width (fireable block etc.)
        self.STATS_DIM = int(stats_dim) if stats_dim is not None else stats_dim_from_env()
        self.LATENT_DIM = latent_dim
        self.num_resblocks = num_resblocks
        self.num_heads = num_heads
        self.no_bn = no_bn
        self.gn = gn
        self.gn_groups = gn_groups
        self.value_pool = value_pool

        # Board encoder
        self.initial_conv = nn.Sequential(
            nn.Conv2d(self.BOARD_CHANNELS, self.LATENT_DIM, kernel_size=7, padding=3,
                      bias=_conv_bias(no_bn, gn)),
            _make_norm(self.LATENT_DIM, no_bn, gn, gn_groups),
            nn.ReLU(),
        )

        self.resblocks = nn.ModuleList([
            ResBlock(self.LATENT_DIM, no_bn=no_bn, gn=gn, gn_groups=gn_groups)
            for _ in range(num_resblocks)
        ])

        # Stats encoder
        self.stats_mlp = nn.Sequential(
            nn.Linear(self.STATS_DIM, self.LATENT_DIM),
            nn.ReLU(),
        )

        # Board embedding is passed through as-is (no LayerNorm).
        # LayerNorm was removed because it destroyed inter-sample variance
        # (encoder output variance is primarily in magnitude, not direction).

        # Policy head - spatial
        self.action_map_conv = nn.Conv2d(self.LATENT_DIM, self.NUM_CLASSES, kernel_size=1)

        # Policy head - class
        self.policy_dropout = nn.Dropout(p=0.5)
        self.policy_base = nn.Sequential(
            nn.Linear(self.LATENT_DIM, self.LATENT_DIM),
            nn.ReLU(),
        )
        self.policy_heads = nn.ModuleList([
            nn.Linear(self.LATENT_DIM, self.NUM_CLASSES) for _ in range(num_heads)
        ])

        # Value head — bare linear output (no Tanh).  The value target
        # (discounted sum of HP differences) can exceed [-1, 1], so Tanh
        # would cap the value network's range and inflate GAE error.
        #
        # ``value_pool`` selects how the spatial feature map is summarised for
        # the value head ("gap" = the original global average over all 361 grid
        # cells — the default, bit-identical to the previous behaviour).
        #   gap      : global mean over all cells              (64)  [default]
        #   gapmask  : mean over the 240 legal cells only      (64)
        #   gapmax   : max over legal cells                    (64)
        #   region   : mean over the left / right halves       (128)
        #   grid     : means over a 4×4 coarse grid            (1024)
        #   attn     : learned 1×1-conv attention pooling      (64)
        #   stats    : NO spatial path — value sees only the 42-dim stats (64);
        #              state_emb shrinks to LATENT_DIM (control experiment)
        # Number of LATENT_DIM blocks the value's spatial summary contributes:
        #   gap/gapmask : 1 block  -> value input 2L (L board + L stats)
        #   gapmax      : 2 blocks (mean + max)
        #   region      : 2 blocks (left/right halves)
        #   grid        : 16 blocks (4×4 coarse grid)
        #   attn        : 1 block  (learned attention pooling)
        self.value_mult = {"gap": 1, "gapmask": 1, "gapmax": 2,
                           "region": 2, "grid": 16, "attn": 1,
                           "stats": 0}[value_pool]
        if value_pool == "attn":
            self.value_attn = nn.Conv2d(self.LATENT_DIM, 1, kernel_size=1)
        self.value_head = nn.Sequential(
            nn.Linear(self.LATENT_DIM * (self.value_mult + 1), self.LATENT_DIM),
            nn.ReLU(),
            nn.Linear(self.LATENT_DIM, 1),
        )

    def forward(self, board: torch.Tensor, stats: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            board: (B, 28, 19, 19)
            stats: (B, 22)
        Returns:
            dict with keys:
              - action_map: (B, 23, 19, 19)
              - state_emb: (B, 128) — board_emb + stats_emb
              - head1_logits, ..., headN_logits: (B, 23) — one per head, N = self.num_heads
              - value: (B, 1)
        """
        # Board encoder
        x = self.initial_conv(board)  # (B, 64, 19, 19)
        for block in self.resblocks:
            x = block(x)  # (B, 64, 19, 19)
        spatial_feat = x  # keep for action map

        # Global average pooling → board embedding (used by the POLICY heads;
        # unchanged in every value_pool variant).
        board_emb = spatial_feat.mean(dim=[2, 3])  # (B, 64)

        # No LayerNorm — board_emb retains its natural variance

        # Stats encoder
        stats_emb = self.stats_mlp(stats)  # (B, 64)

        # Value-head spatial summary (``gap`` = board_emb, i.e. unchanged).
        if self.value_pool == "gap":
            value_spatial = [board_emb]
        elif self.value_pool == "gapmask":
            value_spatial = [_masked_mean(spatial_feat, masks()["mask"])]
        elif self.value_pool == "gapmax":
            mk = masks()["mask"].to(spatial_feat.device)
            value_spatial = [board_emb, (spatial_feat * mk).amax(dim=[2, 3])]
        elif self.value_pool == "region":
            value_spatial = [_masked_mean(spatial_feat, masks()["region"][k])
                             for k in ("left", "right")]
        elif self.value_pool == "grid":
            g = masks()["grid"].to(spatial_feat.device)
            value_spatial = [_masked_mean(spatial_feat, g[i, j])
                             for i in range(4) for j in range(4)]
        elif self.value_pool == "stats":
            # Control: the value head sees ONLY the 42-dim stats (via stats_mlp) —
            # no spatial path at all, so state_emb shrinks to LATENT_DIM.  Used to
            # test whether board features contribute anything to the value
            # (docs/az_value_stats_only_plan.md).
            value_spatial = []
        else:  # attn
            score = self.value_attn(spatial_feat)                       # (B,1,19,19)
            mk = masks()["mask"].to(spatial_feat.device).view(1, 1, 19, 19)
            neg = torch.finfo(score.dtype).min
            w = torch.softmax(score.masked_fill(mk < 0.5, neg).flatten(2), dim=2)
            value_spatial = [(w @ spatial_feat.flatten(2).transpose(1, 2)).squeeze(1)]

        # State embedding
        state_emb = torch.cat(value_spatial + [stats_emb], dim=1)

        # --- Policy head ---
        # Spatial: action map (shared)
        action_map = self.action_map_conv(spatial_feat)  # (B, 23, 19, 19)

        # Class heads (with per-head dropout to prevent shortcut learning)
        policy_base = self.policy_base(board_emb)  # (B, 64)
        result: dict[str, torch.Tensor] = {
            "action_map": action_map,
            "state_emb": state_emb,  # (B, 128) — used by gating network
            "value": self.value_head(state_emb),  # (B, 1)
        }
        for i in range(self.num_heads):
            # Per-head dropout: each head sees a different dropout mask
            # This prevents all heads from converging to the same shortcut
            head_input = self.policy_dropout(policy_base)  # (B, 64)
            result[f"head{i+1}_logits"] = self.policy_heads[i](head_input)  # (B, 23)
        return result

    def get_parameters_as_vector(self) -> np.ndarray:
        """Flatten all parameters into a single vector (for ES)."""
        params = []
        for p in self.parameters():
            params.append(p.data.view(-1).cpu().numpy())
        return np.concatenate(params)

    def set_parameters_from_vector(self, vec: np.ndarray) -> None:
        """Restore parameters from a flattened vector."""
        idx = 0
        for p in self.parameters():
            size = p.numel()
            p.data.copy_(torch.from_numpy(vec[idx: idx + size]).view(p.shape))
            idx += size

    @staticmethod
    def fold_bn_into_state_dict(sd: dict[str, torch.Tensor], eps: float = 1e-5) -> dict[str, torch.Tensor]:
        """Fold BatchNorm parameters into preceding Conv2d layers.

        Returns a state_dict compatible with ``no_bn=True`` models.
        BN weight/bias/running_mean/running_var keys are removed.
        Conv bias keys are added where BN existed.
        """
        import re, copy
        sd = copy.copy(sd)

        # Pattern: for each Conv2d that has a matching BN immediately after
        conv_bn_pairs = [
            ("initial_conv.0", "initial_conv.1"),
        ]
        for i in range(6):
            conv_bn_pairs.append((f"resblocks.{i}.conv1", f"resblocks.{i}.bn1"))
            conv_bn_pairs.append((f"resblocks.{i}.conv2", f"resblocks.{i}.bn2"))

        for conv_prefix, bn_prefix in conv_bn_pairs:
            w_key = f"{conv_prefix}.weight"
            if w_key not in sd:
                continue  # no_bn already, skip

            w = sd[w_key]  # Conv weight
            gamma = sd[f"{bn_prefix}.weight"]  # BN gamma
            beta = sd[f"{bn_prefix}.bias"]      # BN beta
            rm = sd[f"{bn_prefix}.running_mean"]
            rv = sd[f"{bn_prefix}.running_var"]

            # Fold: W' = gamma * W / sqrt(var + eps)
            scale = gamma / torch.sqrt(rv + eps)
            folded_w = w * scale.reshape(-1, 1, 1, 1)
            sd[w_key] = folded_w

            # Fold: b' = beta - gamma * mean / sqrt(var + eps)
            folded_b = beta - scale * rm
            sd[f"{conv_prefix}.bias"] = folded_b

            # Remove BN keys
            for k in list(sd.keys()):
                if k.startswith(bn_prefix):
                    del sd[k]

        return sd

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def create_model(num_resblocks: int = 6, num_heads: int = 3,
                 latent_dim: int = 64, small: bool = False,
                 no_bn: bool = False, gn: bool = False,
                 gn_groups: int = 8, value_pool: str = "gap",
                 stats_dim: int | None = None) -> AntWarNetwork:
    """Create a model.

    Args:
        num_resblocks: Number of residual blocks.
        num_heads: Number of policy heads.
        latent_dim: Latent dimension (ignored if small=True).
        small: If True, creates a smaller model (latent_dim=32,
               num_resblocks=2, 1 head) suitable for limited data.
        no_bn: legacy flag — normalize with Identity (see _make_norm).
        gn: use GroupNorm instead (per-sample stats, no running buffers).
        gn_groups: number of channel groups for GroupNorm (default 8).
        value_pool: how the spatial map is summarised for the VALUE head
            ("gap" = original global average, default; see AntWarNetwork).
        stats_dim: stats width override (default: 42, or 66 with
            ``AZAI_FEAT_FIREABLE`` on — see stats_dim_from_env).
    """
    if small:
        latent_dim = 32
        num_resblocks = 2
        num_heads = 1
    model = AntWarNetwork(num_resblocks=num_resblocks, num_heads=num_heads,
                          latent_dim=latent_dim, no_bn=no_bn, gn=gn,
                          gn_groups=gn_groups, value_pool=value_pool,
                          stats_dim=stats_dim)
    return model


def model_kwargs_from_ckpt(ckpt: dict) -> dict:
    """Architecture kwargs recorded in a checkpoint (shared by all loaders).

    Older checkpoints have no ``gn``/``gn_groups`` → defaults keep them working.
    """
    return {
        "num_resblocks": ckpt.get("num_resblocks", 6),
        "num_heads": ckpt.get("num_heads", 3),
        "latent_dim": ckpt.get("latent_dim", 64),
        "no_bn": ckpt.get("no_bn", True),
        "gn": ckpt.get("gn", False),
        "gn_groups": ckpt.get("gn_groups", 8),
        "value_pool": ckpt.get("value_pool", "gap"),
        # None = derive from the current encoder env (42 off / 66 with fireable)
        "stats_dim": ckpt.get("stats_dim", None),
    }


def create_zero_model(num_resblocks: int = 6, num_heads: int = 3,
                      stats_dim: int | None = None) -> AntWarNetwork:
    """Create a model with all weights set to exactly zero (for testing)."""
    model = AntWarNetwork(num_resblocks=num_resblocks, num_heads=num_heads,
                          stats_dim=stats_dim)
    for p in model.parameters():
        nn.init.zeros_(p)
    # Need to set some non-zero biases to avoid dead ReLU in testing
    # Actually, all-zero should work since we mask illegal actions.
    # Let's leave it all zero for the "pure zero" test.
    return model


def create_tuned_model() -> AntWarNetwork:
    """Create a model with hand-tuned weights to test specific behaviors.

    Strategy: set specific output channels to prefer certain actions.
    """
    model = create_zero_model()
    with torch.no_grad():
        # Make action_map[0] (build Basic) have higher values at position (4,2)
        # action_map shape: (23, 19, 19), but Conv weight shape is (23, 64, 1, 1)
        # We need to go through the whole network, so let's set the final biases instead.

        # Set the conv1×1 bias so channel 0 (build Basic) has a constant offset
        model.action_map_conv.bias[0] = 5.0  # bias for build Basic channel

        # Set head1_logits bias to prefer class 0
        model.policy_heads[0].bias[0] = 5.0

        # Set head2_logits bias to prefer class 16 (downgrade/demolish)
        model.policy_heads[1].bias[16] = 5.0

        # Set head3_logits bias to prefer class 17 (lightning storm)
        model.policy_heads[2].bias[17] = 5.0

    return model


if __name__ == "__main__":
    # Quick smoke test
    model = create_model()
    board = torch.randn(1, 28, 19, 19)
    stats = torch.randn(1, 22)
    out = model(board, stats)
    print(f"Model parameters: {model.count_parameters():,}")
    print(f"action_map:  {out['action_map'].shape}")
    print(f"state_emb:   {out['state_emb'].shape}")
    print(f"head1_logits: {out['head1_logits'].shape}")
    print(f"head2_logits: {out['head2_logits'].shape}")
    print(f"head3_logits: {out['head3_logits'].shape}")
    print(f"value:        {out['value'].shape}")

    zero_model = create_zero_model()
    out_z = zero_model(board, stats)
    print(f"\nZero model output stats:")
    print(f"  action_map range: [{out_z['action_map'].min():.3f}, {out_z['action_map'].max():.3f}]")
    print(f"  value range:      [{out_z['value'].min():.3f}, {out_z['value'].max():.3f}]")

    tuned_model = create_tuned_model()
    out_t = tuned_model(board, stats)
    print(f"\nTuned model output stats:")
    print(f"  head1 argmax: {out_t['head1_logits'].argmax().item()} (expected 0)")
    print(f"  head2 argmax: {out_t['head2_logits'].argmax().item()} (expected 16)")
    print(f"  head3 argmax: {out_t['head3_logits'].argmax().item()} (expected 17)")
