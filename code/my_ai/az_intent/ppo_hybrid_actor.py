"""Small interleaved CNN/attention policy actor for PPO.

Inputs use the PPO observation convention: board (B,28,19,19), stats (B,42),
and packed entities (B,N,11): [type,x,y,is_own,hp_ratio,cooldown,
tower_type_id,ant_kind_id,ant_behavior_id,ant_level,ant_age]. Type 0 is padding,
1 tower, 2 ant. Entity categorical IDs use 0..16 / 0..1 / 0..4 for real
tower types, ant kinds, and behaviors; their final embedding index is padding.
SDK coordinates are (x,y) with y the even-q offset column.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


N_ACTION_CLASSES = 24


def _hex_cells(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return row-major (x,y) indices and axial (q,r), for the 271-cell map."""
    xy = [(x, y) for x in range(19) for y in range(19)
          if max(abs(y - 9), abs(x - (y + 1) // 2 - 4),
                 abs((y - 9) + (x - (y + 1) // 2 - 4))) <= 9]
    coords = torch.tensor(xy, dtype=torch.long, device=device)
    q = coords[:, 1] - 9
    r = coords[:, 0] - (coords[:, 1] + 1) // 2 - 4
    return coords[:, 0], coords[:, 1], torch.stack((q, r), dim=-1)


class ResidualConvStage(nn.Module):
    """Two-convolution residual stage; second 3x3 convolution has 8 groups."""
    def __init__(self, in_ch: int, ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, groups=8)
        self.skip = nn.Identity() if in_ch == ch else nn.Conv2d(in_ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.skip(x) + self.conv2(F.relu(self.conv1(x))))


def _rope(v: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Apply 2D RoPE to half the heads. Nonspatial positions use zero rotation."""
    # v is (B,H,N,D), coords is (B,N,2). Split head channels between q and r.
    rotated_heads = v.shape[1] // 2
    spatial = v[:, :rotated_heads]
    d = v.shape[-1]
    half = (d // 4) * 2
    if half == 0 or rotated_heads == 0:
        return v
    pieces = []
    for axis, start, stop in ((0, 0, half), (1, half, 2 * half)):
        part = spatial[..., start:stop]
        pair_count = part.shape[-1] // 2
        freq = torch.pow(10000.0, -torch.arange(pair_count, device=v.device,
                                                dtype=torch.float32) / max(pair_count, 1))
        angle = coords[..., axis].to(torch.float32).unsqueeze(1).unsqueeze(-1) * freq
        c, s = angle.cos().to(v.dtype), angle.sin().to(v.dtype)
        a, b = part[..., 0::2], part[..., 1::2]
        rotated = torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
        pieces.append(rotated)
    spatial = torch.cat((*pieces, spatial[..., 2 * half:]), dim=-1)
    return torch.cat((spatial, v[:, rotated_heads:]), dim=1)


class CrossUpdate(nn.Module):
    """Shared Q/K/V/O projections for the two directed cross-attention updates."""
    def __init__(self, d: int = 32, heads: int = 4):
        super().__init__()
        self.d, self.heads, self.head_dim = d, heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.norm_q = nn.LayerNorm(d)
        self.norm_ff = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, 96)
        self.ff2 = nn.Linear(96, d)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.heads, self.head_dim).transpose(1, 2)

    def attend(self, query: torch.Tensor, memory: torch.Tensor,
               qcoords: torch.Tensor, mcoords: torch.Tensor,
               memory_mask: torch.Tensor, rope: bool) -> torch.Tensor:
        memory = self.norm_q(memory)
        q, k, v = self._split(self.q(query)), self._split(self.k(memory)), self._split(self.v(memory))
        if rope:
            q, k = _rope(q, qcoords), _rope(k, mcoords)
        # memory_mask=True means valid. Every memory has the two valid stats tokens.
        attn = F.scaled_dot_product_attention(q, k, v,
                    attn_mask=memory_mask[:, None, None, :], dropout_p=0.0)
        return self.o(attn.transpose(1, 2).contiguous().view_as(query))

    def forward(self, grid: torch.Tensor, other: torch.Tensor,
                grid_coords: torch.Tensor, other_coords: torch.Tensor,
                other_mask: torch.Tensor, rope: bool) -> tuple[torch.Tensor, torch.Tensor]:
        # Both query groups read the same block-input states.
        grid_input, other_input = grid, other
        grid = grid_input + self.attend(self.norm_q(grid_input), other_input, grid_coords,
                                        other_coords, other_mask, rope)
        grid = grid + self.ff2(F.relu(self.ff1(self.norm_ff(grid))))
        memory = torch.cat((grid_input, other_input), dim=1)
        mem_coords = torch.cat((grid_coords, other_coords), dim=1)
        mem_mask = torch.cat((torch.ones(grid.shape[:2], dtype=torch.bool, device=grid.device),
                              other_mask), dim=1)
        other = other_input + self.attend(self.norm_q(other_input), memory, other_coords,
                                    mem_coords, mem_mask, rope)
        z = self.norm_ff(other)
        other = other + self.ff2(F.relu(self.ff1(z)))
        return grid, other


class HybridBlock(nn.Module):
    def __init__(self, mediator_tokens: int = 0, rope: bool = False):
        super().__init__()
        self.mediator_tokens, self.rope = int(mediator_tokens), bool(rope)
        self.update = CrossUpdate()

    def forward(self, grid: torch.Tensor, other: torch.Tensor,
                grid_coords: torch.Tensor, other_coords: torch.Tensor,
                other_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grid, other = self.update(grid, other, grid_coords, other_coords,
                                  other_mask, self.rope)
        return grid, other


class HybridActor(nn.Module):
    """62,776-parameter default hybrid 24-class actor (M=0, no RoPE)."""
    def __init__(self, mediator_tokens: int = 0, rope: bool = False,
                 include_class_head: bool = True):
        super().__init__()
        self.mediator_tokens, self.rope = int(mediator_tokens), bool(rope)
        self.include_class_head = bool(include_class_head)
        self.stages = nn.ModuleList((ResidualConvStage(28), ResidualConvStage(32),
                                     ResidualConvStage(32)))
        self.stats_proj = nn.Linear(42, 64)
        self.stats_slots = nn.Parameter(torch.zeros(1, 2, 32))
        self.pos_x = nn.Embedding(19, 32)  # axial q + 9
        self.pos_y = nn.Embedding(19, 32)  # axial r + 9
        self.type_emb = nn.Embedding(3, 32)  # cell, tower, ant
        self.tower_cont = nn.Linear(3, 32)
        self.tower_type = nn.Embedding(18, 32)
        self.ant_cont = nn.Linear(4, 32)
        self.ant_kind = nn.Embedding(3, 32)
        self.ant_behavior = nn.Embedding(6, 32)
        if mediator_tokens:
            self.mediators = nn.Parameter(torch.zeros(1, mediator_tokens, 32))
        self.blocks = nn.ModuleList((HybridBlock(mediator_tokens, rope),
                                     HybridBlock(mediator_tokens, rope)))
        self.action_query = nn.Parameter(torch.zeros(1, 1, 32))
        self.read_q, self.read_k, self.read_v, self.read_o = (
            nn.Linear(32, 32) for _ in range(4))
        self.read_norm_mem, self.read_norm_out = nn.LayerNorm(32), nn.LayerNorm(32)
        if include_class_head:
            self.class_head = nn.Linear(32, N_ACTION_CLASSES)
        self.register_buffer("cell_x", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("cell_y", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("cell_axial", torch.empty(0, 2, dtype=torch.long), persistent=False)
        valid = torch.zeros(19, 19)
        vx, vy, _ = _hex_cells(torch.device("cpu"))
        valid[vx, vy] = 1.0
        self.register_buffer("valid_map", valid.view(1, 1, 19, 19), persistent=False)

    def _geometry(self, device: torch.device):
        if self.cell_x.device != device or self.cell_x.numel() != 271:
            x, y, axial = _hex_cells(device)
            self.cell_x, self.cell_y, self.cell_axial = x, y, axial
        return self.cell_x, self.cell_y, self.cell_axial

    def features(self, board: torch.Tensor, stats: torch.Tensor,
                 entities: torch.Tensor) -> torch.Tensor:
        if board.ndim != 4 or board.shape[1:] != (28, 19, 19):
            raise ValueError(f"board must be (B,28,19,19), got {tuple(board.shape)}")
        if stats.shape != (board.shape[0], 42):
            raise ValueError(f"stats must be (B,42), got {tuple(stats.shape)}")
        if entities.ndim != 3 or entities.shape[0] != board.shape[0] or entities.shape[2] != 11:
            raise ValueError(f"entities must be (B,N,11), got {tuple(entities.shape)}")
        b, dev = board.shape[0], board.device
        # Adapter packs live entities contiguously before type-0 padding. Trim
        # the shared batch tail to avoid a large mostly-masked attention memory.
        entity_valid = (entities[..., 0] == 1) | (entities[..., 0] == 2)
        max_entities = int(entity_valid.sum(dim=1).max().item()) if b else 0
        entities = entities[:, :max_entities]
        cx, cy, axial = self._geometry(dev)
        gcoords = axial.unsqueeze(0).expand(b, -1, -1)
        gpos = self.pos_x((axial[:, 0] + 9).clamp(0, 18)) + self.pos_y((axial[:, 1] + 9).clamp(0, 18))
        # Spatial stage A.
        valid_map = self.valid_map.to(device=dev, dtype=board.dtype)
        x = self.stages[0](board) * valid_map
        grid = x[:, :, cx, cy].transpose(1, 2)
        grid = grid + gpos.unsqueeze(0)
        grid = grid + self.type_emb.weight[0]
        st = self.stats_proj(stats).view(b, 2, 32) + self.stats_slots
        typ = entities[..., 0].long()
        ex, ey = entities[..., 1].long(), entities[..., 2].long()
        eq = ey - 9
        er = ex - (ey + 1) // 2 - 4
        pos = self.pos_x((eq + 9).clamp(0, 18)) + self.pos_y((er + 9).clamp(0, 18))
        own, hp, cd = entities[..., 3:4], entities[..., 4:5], entities[..., 5:6]
        twid = entities[..., 6].long().clamp(0, 17)
        tw = self.tower_cont(torch.cat((own, hp, cd), dim=-1)) + self.tower_type(twid)
        kind = entities[..., 7].long().clamp(0, 2)
        beh = entities[..., 8].long().clamp(0, 5)
        ant = self.ant_cont(torch.cat((own, hp, entities[..., 9:11]), dim=-1))
        ant = ant + self.ant_kind(kind) + self.ant_behavior(beh)
        tw = tw + pos + self.type_emb.weight[1]
        ant = ant + pos + self.type_emb.weight[2]
        is_tw, is_ant = typ == 1, typ == 2
        ent = torch.where(is_tw.unsqueeze(-1), tw, ant)
        ent = torch.where((is_tw | is_ant).unsqueeze(-1), ent, torch.zeros_like(ent))
        # Entity input positions in SDK even-q axial coordinates; padding at 0,0.
        ecoords = torch.stack((eq, er), dim=-1)
        ecoords = torch.where((is_tw | is_ant).unsqueeze(-1), ecoords, torch.zeros_like(ecoords))
        other = torch.cat((st, ent), dim=1)
        other_coords = torch.cat((grid.new_zeros(b, 2, 2), ecoords), dim=1)
        other_mask = torch.cat((torch.ones(b, 2, dtype=torch.bool, device=dev),
                                is_tw | is_ant), dim=1)
        if self.mediator_tokens:
            med = self.mediators.expand(b, -1, -1)
            other = torch.cat((other, med), dim=1)
            other_coords = torch.cat((other_coords, other_coords.new_zeros(
                b, self.mediator_tokens, 2)), dim=1)
            other_mask = torch.cat((other_mask, torch.ones(
                b, self.mediator_tokens, dtype=torch.bool, device=dev)), dim=1)
        grid, other = self.blocks[0](grid, other, gcoords, other_coords, other_mask)

        # Spatial stage B, then second fusion block.
        flat = x.new_zeros(b, 32, 19 * 19)
        flat = flat.index_copy(2, cx * 19 + cy, grid.transpose(1, 2))
        x = flat.view(b, 32, 19, 19)
        x = self.stages[1](x)
        x = x * valid_map.to(dtype=x.dtype)
        grid = x[:, :, cx, cy].transpose(1, 2) + gpos.unsqueeze(0)
        grid, other = self.blocks[1](grid, other, gcoords, other_coords, other_mask)

        # Spatial stage C and final cell features for query readout.
        flat = x.new_zeros(b, 32, 19 * 19)
        flat = flat.index_copy(2, cx * 19 + cy, grid.transpose(1, 2))
        x = flat.view(b, 32, 19, 19)
        x = self.stages[2](x)
        x = x * valid_map.to(dtype=x.dtype)
        grid = x[:, :, cx, cy].transpose(1, 2) + gpos.unsqueeze(0)

        memory = torch.cat((grid, other), dim=1)
        memory_coords = torch.cat((gcoords, other_coords), dim=1)
        memory_mask = torch.cat((torch.ones(b, 271, dtype=torch.bool, device=dev), other_mask), dim=1)
        q = self.action_query.expand(b, -1, -1)
        memory = self.read_norm_mem(memory)
        qv = self.read_q(q).view(b, 1, 4, 8).transpose(1, 2)
        kv = self.read_k(memory).view(b, -1, 4, 8).transpose(1, 2)
        vv = self.read_v(memory).view(b, -1, 4, 8).transpose(1, 2)
        if self.rope:
            qcoords = qv.new_zeros(b, 1, 2)
            qv, kv = _rope(qv, qcoords), _rope(kv, memory_coords)
        result = F.scaled_dot_product_attention(
            qv, kv, vv, attn_mask=memory_mask[:, None, None, :]
        ).transpose(1, 2).reshape(b, 1, 32)
        result = q + self.read_o(result)
        return self.read_norm_out(result[:, 0])

    def forward(self, board: torch.Tensor, stats: torch.Tensor,
                entities: torch.Tensor) -> torch.Tensor:
        feat = self.features(board, stats, entities)
        if not self.include_class_head:
            return feat
        return self.class_head(feat)
