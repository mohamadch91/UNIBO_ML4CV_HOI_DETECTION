"""Run the frozen networks once per image and store what they output.

    python extract.py detector trainval   boxes, classes and scores (RT-DETR R101, COCO detection)
    python extract.py clip trainval       ViT-L/14 patch features (24x24 grid, 1024 channels)

The first argument is detector, clip or dinov2, the second is a split (trainval or test).

The interaction head trains on these files, so the heavy networks never run during training.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms
from tqdm import tqdm

from data import WORK, image_path, load_coco, load_split_ids

CACHE = WORK / "cache"
DETECTOR = "PekingU/rtdetr_r101vd"
ENCODERS = {"clip": "openai/clip-vit-large-patch14-336", "dinov2": "facebook/dinov2-large"}
SIDE, GRID, DIM = 336, 24, 1024
MIN_SCORE, NMS_IOU = 0.05, 0.7


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Images(Dataset):
    """Images squashed to side x side, so normalised box coordinates carry over directly."""

    def __init__(self, records, side, mean=(0, 0, 0), std=(1, 1, 1), resample=Image.BICUBIC):
        self.records, self.side, self.resample = records, side, resample
        self.mean, self.std = (torch.tensor(v).view(3, 1, 1) for v in (mean, std))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        image = Image.open(image_path(self.records[i])).convert("RGB")
        image = image.resize((self.side, self.side), self.resample)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1) / 255
        return i, (pixels - self.mean) / self.std


def detect(records, device, batch_size=16, workers=6):
    """dict image_id -> {boxes [N,4] xyxy pixels, labels [N] in 0..79, scores [N]}."""
    from transformers import RTDetrForObjectDetection
    model = RTDetrForObjectDetection.from_pretrained(DETECTOR).to(device).eval()
    loader = DataLoader(Images(records, 640, resample=Image.BILINEAR), batch_size, num_workers=workers)
    results = {}
    for index, pixels in tqdm(loader, desc="detector"):
        with torch.no_grad():
            out = model(pixels.to(device))
        probs, all_boxes = out.logits.sigmoid().float().cpu(), out.pred_boxes.float().cpu()
        for i, prob, box in zip(index.tolist(), probs, all_boxes):
            query, label = torch.nonzero(prob > MIN_SCORE, as_tuple=True)
            score = prob[query, label]
            w, h = records[i]["width"], records[i]["height"]
            cx, cy, bw, bh = box[query].unbind(-1)
            xyxy = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                (cx + bw / 2) * w, (cy + bh / 2) * h], -1)
            xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, w)
            xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, h)
            keep = batched_nms(xyxy, score, label, NMS_IOU)[:100]
            results[records[i]["id"]] = dict(boxes=xyxy[keep].numpy(), labels=label[keep].numpy(),
                                             scores=score[keep].numpy())
    return results


def load_encoder(name, device):
    """Returns pixels -> [B, 1 + 576, 1024]: the global token, then the patch tokens."""
    from transformers import AutoModel, CLIPVisionModel
    if name == "clip":
        # use_safetensors=False: this repository only has a .bin file, and without the flag
        # transformers waits on the Hub for a converted copy and the script never exits.
        model = CLIPVisionModel.from_pretrained(ENCODERS[name], dtype=torch.float16,
                                                use_safetensors=False)
        model = model.to(device).eval()
        # The last CLIP layer is trained only through the global token, so its patch tokens
        # lose their spatial meaning. The layer before it keeps it.
        return lambda x: model(x, output_hidden_states=True).hidden_states[-2]
    model = AutoModel.from_pretrained(ENCODERS[name], dtype=torch.float16).to(device).eval()
    return lambda x: model(x).last_hidden_state


NORMALISATION = {
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    "dinov2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def feature_file(name, split):
    return CACHE / f"{name}_{split}.npy"


def detection_file(split):
    return CACHE / f"detections_{split}.pt"


def encode(records, name, split, device, batch_size=16, workers=6):
    """Writes [num images, 577, 1024] float16 to disk, one row per record, in order."""
    encoder = load_encoder(name, device)
    partial = CACHE / f"{name}_{split}.partial.npy"
    store = np.lib.format.open_memmap(partial, "w+", np.float16,
                                      (len(records), 1 + GRID * GRID, DIM))
    loader = DataLoader(Images(records, SIDE, *NORMALISATION[name]), batch_size, num_workers=workers)
    for index, pixels in tqdm(loader, desc=name):
        with torch.no_grad():
            tokens = encoder(pixels.to(device, torch.float16))
        store[index.numpy()] = tokens.cpu().numpy()
    store.flush()
    partial.rename(feature_file(name, split))  # only a complete file gets the final name


def split_records(split):
    """Image records of a split, sorted by id. This order defines the rows of the feature files."""
    _, images, _, _ = load_coco()
    return [images[i] for i in sorted(load_split_ids(split).tolist())]


def main(what, split):
    CACHE.mkdir(parents=True, exist_ok=True)
    records, device = split_records(split), pick_device()
    if what == "detector":
        torch.save(detect(records, device), detection_file(split))
    else:
        encode(records, what, split, device)


if __name__ == "__main__":
    main(*sys.argv[1:3])
