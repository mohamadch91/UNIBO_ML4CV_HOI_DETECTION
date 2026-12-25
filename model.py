"""The interaction head: the only part of the pipeline that is trained.

Input:  detected boxes of one image and the frozen encoder's patch features.
Output: for every (human, object) pair, one logit per object role ("does this human hold this
        object?"), and for every human alone, one logit per action.

Each human also gets one "no object" token. It answers "does the human perform the action while the
object is missing or out of view?" and carries the action scores, including walk, stand, run, smile.
"""
import torch
from torch import nn
from torchvision.ops import roi_align

GRID, NUM_CLASSES, NO_OBJECT = 24, 80, 80


def pair_geometry(human, obj, has_object):
    """Position, size and relative layout of two sets of normalised xyxy boxes [T, 4] -> [T, 14]."""
    def center_size(b):
        return (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]).clamp(min=1e-3)
    (hc, hs), (oc, os_) = center_size(human), center_size(obj)
    corner = torch.minimum(human[:, 2:], obj[:, 2:]) - torch.maximum(human[:, :2], obj[:, :2])
    overlap = corner.clamp(min=0).prod(-1, keepdim=True)
    iou = overlap / (hs.prod(-1, keepdim=True) + os_.prod(-1, keepdim=True) - overlap)
    inside = overlap / os_.prod(-1, keepdim=True)  # share of the object that is inside the human box
    relative = torch.cat([oc, os_, (oc - hc) / hs, torch.log(os_ / hs), iou, inside], -1)
    return torch.cat([hc, hs, relative * has_object[:, None]], -1)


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
        batch = tokens.shape[0]
        memory = self.patch_proj(tokens[:, 1:])                                  # [B, 576, D]
        grid = memory.transpose(1, 2).reshape(batch, -1, GRID, GRID)

        image, human, obj = pairs["image"], pairs["human"], pairs["object"]
        has_object = (pairs["cls"] != NO_OBJECT).float()
        union = torch.cat([torch.minimum(human[:, :2], obj[:, :2]),
                           torch.maximum(human[:, 2:], obj[:, 2:])], -1)
        union = torch.where(has_object[:, None] > 0, union, human)

        def region(boxes):  # mean patch feature inside each box
            rois = torch.cat([image[:, None].to(boxes), boxes * GRID], 1)
            return roi_align(grid, rois, output_size=5, sampling_ratio=2, aligned=True).mean((2, 3))

        x = self.fuse(torch.cat([
            region(human), region(obj) * has_object[:, None], region(union),
            self.image_proj(tokens[:, 0])[image], self.object_class(pairs["cls"]),
            self.geometry(pair_geometry(human, obj, has_object))], -1))

        if len(self.decoder):
            slot, width = pairs["slot"], int(pairs["slot"].max()) + 1
            padded = x.new_zeros(batch, width, x.shape[-1])
            padding = torch.ones(batch, width, dtype=torch.bool, device=x.device)
            padded[image, slot] = x
            padding[image, slot] = False
            for layer in self.decoder:
                padded = layer(padded, padding, memory, self.patch_pos)
            x = padded[image, slot]
        x = self.norm(x)
        return self.role_head(x), self.action_head(x)


def focal_loss(logits, targets, gamma=2.0, alpha=0.5):
    """Binary cross-entropy that down-weights the many easy negatives; divided by the positives."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = logits.sigmoid()
    miss = targets * (1 - p) + (1 - targets) * p
    weight = targets * alpha + (1 - targets) * (1 - alpha)
    return (weight * miss ** gamma * bce).sum() / targets.sum().clamp(min=1)
