"""The interaction head: the only part of the pipeline that is trained.

Input:  detected boxes of one image and the frozen encoder's patch features.
Output: for every (human, object) pair, one logit per object role ("does this human hold this
        object?"), and for every human alone, one logit per action.

Each human also gets one "no object" token. It answers "does the human perform the action while the
object is missing or out of view?" and carries the action scores, including walk, stand, run, smile.
"""
import torch
from torch import nn

GRID, NUM_CLASSES, NO_OBJECT = 24, 80, 80


def pair_geometry(human, obj, has_object):
    """Position, size and relative layout of normalised xyxy boxes [..., 4] -> [..., 14]."""
    def center_size(b):
        return (b[..., :2] + b[..., 2:]) / 2, (b[..., 2:] - b[..., :2]).clamp(min=1e-3)
    (h_center, h_size), (o_center, o_size) = center_size(human), center_size(obj)
    corner = torch.minimum(human[..., 2:], obj[..., 2:]) - torch.maximum(human[..., :2], obj[..., :2])
    overlap = corner.clamp(min=0).prod(-1, keepdim=True)
    h_area, o_area = h_size.prod(-1, keepdim=True), o_size.prod(-1, keepdim=True)
    relative = torch.cat([o_center, o_size, (o_center - h_center) / h_size,
                          torch.log(o_size / h_size),
                          overlap / (h_area + o_area - overlap),  # IoU
                          overlap / o_area], -1)                  # share of the object in the human box
    return torch.cat([h_center, h_size, relative * has_object], -1)


def region_weights(boxes):
    """Share of each box [..., 4] lying on each patch of the grid -> [..., 576], summing to 1.

    Multiplying these weights with the patch features gives the exact average over the box.
    """
    edges = torch.arange(GRID, device=boxes.device)
    low, high = boxes[..., :2, None] * GRID, boxes[..., 2:, None] * GRID
    high = torch.maximum(high, low + 1e-2)
    cover = (torch.minimum(high, edges + 1) - torch.maximum(low, edges)).clamp(min=0)  # [..., 2, 24]
    weights = (cover[..., 1, :, None] * cover[..., 0, None, :]).flatten(-2)            # rows, columns
    return weights / weights.sum(-1, keepdim=True).clamp(min=1e-6)


class DecoderLayer(nn.Module):
    """Pairs look at each other (self-attention), then at the image patches (cross-attention)."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * dim, dim))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, padding, memory, memory_pos):
        y = self.norms[0](x)
        x = x + self.drop(self.self_attn(y, y, y, key_padding_mask=padding, need_weights=False)[0])
        y = self.norms[1](x)
        x = x + self.drop(self.cross_attn(y, memory + memory_pos, memory, need_weights=False)[0])
        return x + self.drop(self.ffn(self.norms[2](x)))


class InteractionHead(nn.Module):
    def __init__(self, num_actions, num_roles, feat_dim=1024, dim=256, layers=2, heads=8,
                 dropout=0.1):
        """layers=0 removes the decoder: each pair is then classified from its own regions only."""
        super().__init__()
        self.config = dict(num_actions=num_actions, num_roles=num_roles, feat_dim=feat_dim, dim=dim,
                           layers=layers, heads=heads, dropout=dropout)
        self.patch_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, dim))
        self.image_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, dim))
        self.object_class = nn.Embedding(NUM_CLASSES + 1, dim)
        self.geometry = nn.Sequential(nn.Linear(14, dim), nn.GELU(), nn.Linear(dim, dim))
        self.fuse = nn.Sequential(nn.LayerNorm(6 * dim), nn.Linear(6 * dim, 2 * dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.patch_pos = nn.Parameter(torch.randn(1, GRID * GRID, dim) * 0.02)
        self.decoder = nn.ModuleList(DecoderLayer(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.role_head = nn.Linear(dim, num_roles)
        self.action_head = nn.Linear(dim, num_actions)
        for head in (self.role_head, self.action_head):  # start from a low probability: most are 0
            nn.init.constant_(head.bias, -4.0)

    def forward(self, tokens, pairs):
        """tokens [B, 1+576, C]. pairs: dict of flat tensors over all T pairs of the batch:
        image [T], slot [T] (position inside its image), human/object [T, 4] in [0, 1], cls [T].
        Returns role logits [T, R] and action logits [T, A]."""
        # From flat pairs to one padded row of pairs per image.
        image, slot = pairs["image"], pairs["slot"]
        batch, width = tokens.shape[0], int(slot.max()) + 1

        def pad(values, fill=0):
            out = values.new_full((batch, width, *values.shape[1:]), fill)
            out[image, slot] = values
            return out

        human, obj, cls = pad(pairs["human"]), pad(pairs["object"]), pad(pairs["cls"], NO_OBJECT)
        padding = pad(torch.zeros_like(slot, dtype=torch.bool), True)
        has_object = (cls != NO_OBJECT)[..., None].float()
        # For a "no object" token the object box equals the human box, so the union does too.
        union = torch.cat([torch.minimum(human[..., :2], obj[..., :2]),
                           torch.maximum(human[..., 2:], obj[..., 2:])], -1)

        patches = self.patch_proj(tokens[:, 1:])                                 # [B, 576, D]
        x = self.fuse(torch.cat([
            region_weights(human) @ patches,
            region_weights(obj) @ patches * has_object,
            region_weights(union) @ patches,
            self.image_proj(tokens[:, :1]).expand(-1, width, -1),
            self.object_class(cls),
            self.geometry(pair_geometry(human, obj, has_object))], -1))          # [B, W, D]
        for layer in self.decoder:
            x = layer(x, padding, patches, self.patch_pos)
        x = x[image, slot]
        x = self.norm(x)
        return self.role_head(x), self.action_head(x)


def focal_loss(logits, targets, gamma=2.0, alpha=0.5):
    """Binary cross-entropy that down-weights the many easy negatives; divided by the positives."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = logits.sigmoid()
    miss = targets * (1 - p) + (1 - targets) * p
    weight = targets * alpha + (1 - targets) * (1 - alpha)
    return (weight * miss ** gamma * bce).sum() / targets.sum().clamp(min=1)
