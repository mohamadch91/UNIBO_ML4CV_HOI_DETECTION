"""Candidate pairs, training targets, the training loop, inference and evaluation."""
import contextlib
import io
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou

from data import PERSON, load_ground_truth, load_split_ids, load_vocabulary, split_files
from eval_vcoco import VCOCOeval
from extract import detection_file, feature_file, pick_device, split_records
from model import NO_OBJECT, InteractionHead, focal_loss

MAX_HUMANS, MAX_OBJECTS, BOX_SCORE = 15, 25, 0.1


def select_candidates(det, truth=None, jitter=0.0):
    """Picks the human and object boxes to pair up. A person can also be the object of a pair.

    For training, `truth` adds the ground-truth boxes and `jitter` shifts every box edge a little.
    Returns human boxes and scores, then object boxes, scores and classes.
    """
    boxes, scores, labels = (torch.from_numpy(det[k]) for k in ("boxes", "scores", "labels"))
    if truth is not None:
        boxes = torch.cat([torch.from_numpy(truth["boxes"]), boxes])
        scores = torch.cat([torch.ones(len(truth["boxes"])), scores])
        labels = torch.cat([torch.from_numpy(truth["labels"]), labels])
    if jitter and len(boxes):
        size = (boxes[:, 2:] - boxes[:, :2]).repeat(1, 2)
        boxes = boxes + (torch.rand_like(boxes) * 2 - 1) * jitter * size
    order = scores.argsort(descending=True, stable=True)
    order = order[scores[order] >= BOX_SCORE]
    people = order[labels[order] == PERSON][:MAX_HUMANS]
    if len(people) == 0:  # nobody is confident enough: keep the best person if there is one
        people = torch.nonzero(labels == PERSON)[:, 0]
        people = people[scores[people].argsort(descending=True)][:1]
    things = order[:MAX_OBJECTS]
    # `same` marks an object candidate that is the human itself, so it is not paired with itself
    same = people[:, None] == things[None]
    return boxes[people], scores[people], boxes[things], scores[things], labels[things], same


def build_pairs(same):
    """Indices (human, object) of every pair, after one (human, -1) "no object" token per human."""
    h, o = torch.nonzero(~same, as_tuple=True)
    people = torch.arange(same.shape[0])
    return torch.cat([people, h]), torch.cat([torch.full_like(people, -1), o])


def match_targets(truth, humans, objects, h, o, role_action):
    """Labels of the pairs of one image, following the evaluator's matching rule.

    Returns role targets [T, R], action targets [T, A] and a mask [T] of the pairs to train on.
    """
    T = len(h)
    role_t = torch.zeros(T, truth["objects"].shape[1])
    action_t = torch.zeros(T, truth["actions"].shape[1])
    if len(truth["humans"]) == 0 or T == 0:
        return role_t, action_t, torch.ones(T, dtype=torch.bool)
    gt_boxes = torch.from_numpy(truth["boxes"])
    gt_actions, gt_objects = torch.from_numpy(truth["actions"]), torch.from_numpy(truth["objects"])

    best_iou, person = box_iou(humans, gt_boxes[truth["humans"]]).max(1)
    matched, person = best_iou[h] >= 0.5, person[h]
    valid = torch.from_numpy(truth["known"])[person]  # V-COCO did not annotate every person
    action_t = gt_actions[person] * matched[:, None]

    target = gt_objects[person]                       # [T, R] ground-truth object box, or -1
    alone = o < 0
    # A real pair is positive when its object box covers the annotated object.
    overlap = torch.zeros(T, len(gt_boxes))
    if len(objects):
        overlap[~alone] = box_iou(objects, gt_boxes)[o[~alone]]
    covers = (overlap.gather(1, target.clamp(min=0)) >= 0.5) & (target >= 0)
    # A "no object" token is positive when the action happens but its object is not annotated.
    missing = (gt_actions[person][:, role_action] > 0) & (target < 0)
    role_t = torch.where(alone[:, None], missing, covers).float() * matched[:, None]
    return role_t, action_t, valid


class PairDataset(Dataset):
    """One item per image: encoder features, candidate pairs and (for training) their targets."""

    def __init__(self, features, split, vocab, train=False):
        """`features` is "clip" or "dinov2". `split` is train, val, trainval or test."""
        store = "test" if split == "test" else "trainval"
        records = split_records(store)
        rows = {r["id"]: i for i, r in enumerate(records)}
        self.ids = sorted(load_split_ids(split).tolist())
        self.rows = [rows[i] for i in self.ids]
        self.sizes = {r["id"]: (r["width"], r["height"]) for r in records}
        self.path, self.tokens = feature_file(features, store), None
        self.detections = torch.load(detection_file(store), weights_only=False)
        self.truth = load_ground_truth(split, vocab) if train else None
        self.role_action = torch.tensor([a for a, _ in vocab.roles])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        if self.tokens is None:  # opened here so that every worker has its own handle
            self.tokens = np.load(self.path, mmap_mode="r")
        image_id = self.ids[i]
        truth = self.truth[image_id] if self.truth else None
        humans, h_score, objects, o_score, cls, same = select_candidates(
            self.detections[image_id], truth, jitter=0.05 if truth else 0.0)
        h, o = build_pairs(same)
        scale = torch.tensor(self.sizes[image_id] * 2, dtype=torch.float32)
        alone = o < 0
        obj = torch.where(alone[:, None], humans[h], objects[o] if len(objects) else humans[h])
        item = dict(image_id=image_id, tokens=torch.from_numpy(np.array(self.tokens[self.rows[i]])),
                    human=(humans[h] / scale).clamp(0, 1), object=(obj / scale).clamp(0, 1),
                    cls=torch.where(alone, NO_OBJECT, cls[o] if len(cls) else NO_OBJECT),
                    slot=torch.arange(len(h)))
        if truth:
            item["roles"], item["actions"], item["valid"] = match_targets(
                truth, humans, objects, h, o, self.role_action)
        else:  # what is needed to write the predictions
            item.update(h=h, human_box=humans[h], object_box=obj,
                        h_score=h_score[h], o_score=torch.where(alone, 1.0, o_score[o])
                        if len(o_score) else torch.ones(len(h)))
        return item


def collate(items):
    """Concatenates the pairs of all images; `image` says which image each pair belongs to."""
    batch = {k: torch.cat([it[k] for it in items]) for k in items[0] if k not in ("image_id", "tokens")}
    batch["image"] = torch.cat([torch.full((len(it["slot"]),), i) for i, it in enumerate(items)])
    batch["tokens"] = torch.stack([it["tokens"] for it in items])
    batch["image_id"] = [it["image_id"] for it in items]
    return batch


def forward(model, batch, device):
    pairs = {k: batch[k].to(device) for k in ("image", "slot", "human", "object", "cls")}
    return model(batch["tokens"].to(device).float(), pairs)


def train(features, split, layers=2, epochs=12, lr=2e-4, batch_size=16, seed=0, workers=4,
          device=None, log=print, **head_options):
    """Trains an interaction head and returns it with its loss history."""
    device, vocab = device or pick_device(), load_vocabulary()
    torch.manual_seed(seed)
    model = InteractionHead(len(vocab.actions), len(vocab.roles), layers=layers, **head_options).to(device)
    loader = DataLoader(PairDataset(features, split, vocab, train=True), batch_size, shuffle=True,
                        num_workers=workers, collate_fn=collate, drop_last=True,
                        persistent_workers=workers > 0)
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                                   {"params": rest, "weight_decay": 0.0}], lr=lr)
    steps, warmup = epochs * len(loader), len(loader) // 2
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))
    history = []
    for epoch in range(epochs):
        model.train()
        total, start = torch.zeros(2, device=device), time.time()
        for batch in loader:
            role_logits, action_logits = forward(model, batch, device)
            valid = batch["valid"].to(device)
            alone = valid & (batch["cls"].to(device) == NO_OBJECT)  # actions: one token per human
            role_loss = focal_loss(role_logits[valid], batch["roles"].to(device)[valid])
            action_loss = focal_loss(action_logits[alone], batch["actions"].to(device)[alone])
            optimizer.zero_grad()
            (role_loss + action_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += torch.stack([role_loss.detach(), action_loss.detach()])
        role, action = (total / len(loader)).tolist()
        history.append(dict(epoch=epoch + 1, role_loss=role, action_loss=action))
        log(f"epoch {epoch + 1:2d}  role loss {role:.4f}  action loss {action:.4f}  "
            f"{time.time() - start:.0f}s")
    return model.eval(), history


@torch.no_grad()
def predict(model, features, split, batch_size=32, workers=4, device=None):
    """Raw outputs per image: boxes, detector scores and interaction probabilities of every pair."""
    device, vocab = device or next(model.parameters()).device, load_vocabulary()
    loader = DataLoader(PairDataset(features, split, vocab), batch_size, num_workers=workers,
                        collate_fn=collate)
    outputs = {}
    for batch in loader:
        if len(batch["slot"]) == 0:
            continue
        roles, actions = (x.sigmoid().float().cpu().numpy() for x in forward(model, batch, device))
        for i, image_id in enumerate(batch["image_id"]):
            m = (batch["image"] == i).numpy()
            outputs[image_id] = dict(roles=roles[m], actions=actions[m], **{
                k: batch[k].numpy()[m] for k in ("h", "human_box", "object_box", "h_score",
                                                 "o_score", "cls")})
    return outputs


def to_detections(outputs, vocab, power=1.0, min_prob=0.005):
    """Converts raw outputs to the evaluator's format, one dictionary per pair.

    Pair confidence = (human score * object score) ** power * interaction probability.
    A "no object" token writes an all-zero object box, as Scenario 1 asks, and the agent scores.
    Interactions below `min_prob` are left out, which the evaluator reads as "not predicted".
    """
    detections = []
    for image_id, out in outputs.items():
        box_score = (out["h_score"] * out["o_score"]) ** power
        for t in range(len(box_score)):
            alone = out["cls"][t] == NO_OBJECT
            det = {"image_id": image_id, "person_box": out["human_box"][t]}
            box = np.zeros(4) if alone else out["object_box"][t]
            for r in np.flatnonzero(out["roles"][t] >= min_prob):
                det[vocab.role_names[r]] = np.append(box, box_score[t] * out["roles"][t, r])
            if alone:
                for a, name in enumerate(vocab.actions):
                    det[f"{name}_agent"] = box_score[t] * out["actions"][t, a]
            detections.append(det)
    return detections


_evaluators = {}


def evaluate(detections, split):
    """Runs the provided eval_vcoco.py. Returns its result: agent, scenario_1 and scenario_2 AP."""
    with contextlib.redirect_stdout(io.StringIO()):
        if split not in _evaluators:
            evaluator = _evaluators[split] = VCOCOeval(*split_files(split))
            truth = evaluator._get_vcocodb()  # slow and always the same, so build it only once
            evaluator._get_vcocodb = lambda: truth
        return _evaluators[split]._do_eval(detections, ovr_thresh=0.5, verbose=False)


def save_head(model, path, **info):
    """Half precision keeps the file far below the 20 MB submission limit."""
    state = {k: v.half().cpu() for k, v in model.state_dict().items()}
    torch.save(dict(config=model.config, state=state, **info), path)


def load_head(path, device=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = InteractionHead(**saved["config"])
    model.load_state_dict(saved["state"])
    return model.float().to(device or pick_device()).eval(), saved
