"""V-COCO loading: ground truth per image and the action/role vocabulary.

Sample mode: with the environment variable HOI_SAMPLE=64, every split is cut to 64 random images and
all outputs go to sample_run/. It checks that the code runs; its scores mean nothing.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "data/images"
ANN = ROOT / "data/annotations"
COCO_JSON = ANN / "instances_vcoco_all_2014.json"
SAMPLE = int(os.environ.get("HOI_SAMPLE", 0))   # images per split, 0 = the whole dataset
WORK = ROOT / "sample_run" if SAMPLE else ROOT  # where cache/, results/ and weights/ are written
PERSON = 0  # index of "person" among the 80 contiguous COCO classes


def load_split_ids(split):
    """Image ids of train, val, trainval or test."""
    if SAMPLE and split == "trainval":
        return np.concatenate([load_split_ids("train"), load_split_ids("val")])
    ids = np.loadtxt(ANN / f"splits/vcoco_{split}.ids", dtype=np.int64)
    return np.random.default_rng(0).permutation(ids)[:SAMPLE] if SAMPLE else ids


def split_files(split):
    """(V-COCO annotation file, COCO annotation file, image-id file): the arguments of VCOCOeval."""
    annotations, id_file = ANN / f"vcoco/vcoco_{split}.json", ANN / f"splits/vcoco_{split}.ids"
    if SAMPLE:  # the evaluator needs files that list exactly the sampled images
        ids, verbs = load_split_ids(split), json.loads(annotations.read_text())
        for verb in verbs:
            keep = np.isin(verb["image_id"], ids)
            roles = np.array(verb["role_object_id"]).reshape(len(verb["role_name"]), -1)
            verb["role_object_id"] = roles[:, keep].flatten().tolist()
            for key in ("image_id", "ann_id", "label"):
                verb[key] = np.array(verb[key])[keep].tolist()
        folder = WORK / "annotations"
        folder.mkdir(parents=True, exist_ok=True)
        annotations, id_file = folder / f"vcoco_{split}.json", folder / f"vcoco_{split}.ids"
        annotations.write_text(json.dumps(verbs))
        np.savetxt(id_file, ids, fmt="%d")
    return str(annotations), str(COCO_JSON), str(id_file)


def load_coco():
    """Image records by id, the 80 class names, and the map from COCO category id to 0..79."""
    coco = json.loads(COCO_JSON.read_text())
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    images = {im["id"]: im for im in coco["images"]}
    cat_to_idx = {c["id"]: i for i, c in enumerate(categories)}
    return coco, images, [c["name"] for c in categories], cat_to_idx


def image_path(record):
    folder = "train2014" if "train2014" in record["file_name"] else "val2014"
    return IMAGES / folder / record["file_name"]


@dataclass
class Vocabulary:
    """`actions`: the 26 verbs. `roles`: (action index, key used by the evaluator) per object role."""
    actions: list
    roles: list

    @property
    def role_names(self):
        return [key for _, key in self.roles]


def load_vocabulary():
    verbs = json.loads((ANN / "vcoco/vcoco_train.json").read_text())
    actions = [v["action_name"] for v in verbs]
    roles = [(a, f"{v['action_name']}_{r}")
             for a, v in enumerate(verbs) for r in v["role_name"][1:]]
    return Vocabulary(actions, roles)


def load_ground_truth(split, vocab):
    """Ground truth of every image in `split`, as a dict image_id -> dict of arrays.

    boxes   [N, 4]  xyxy boxes of all COCO instances        labels [N]  class index 0..79
    humans  [H]     indices into `boxes` of the people
    known   [H]     whether V-COCO annotated the person's actions (the evaluator ignores the rest)
    actions [H, 26] 1 where the person performs the action
    objects [H, R]  index into `boxes` of the role's object, or -1 when there is none
    """
    coco, _, _, cat_to_idx = load_coco()
    ids = set(load_split_ids(split).tolist())
    instances = {i: [] for i in ids}
    for ann in coco["annotations"]:
        if ann["image_id"] in ids:
            instances[ann["image_id"]].append(ann)

    # person annotation id -> (action vector, annotation id of each role's object)
    people = {}
    verbs = json.loads((ANN / f"vcoco/vcoco_{split}.json").read_text())
    first_role = np.cumsum([0] + [len(v["role_name"]) - 1 for v in verbs])
    for a, verb in enumerate(verbs):
        assert verb["action_name"] == vocab.actions[a]
        role_ids = np.array(verb["role_object_id"]).reshape(len(verb["role_name"]), -1)
        for k, (ann_id, label) in enumerate(zip(verb["ann_id"], verb["label"])):
            if ann_id not in people:
                people[ann_id] = (np.zeros(len(vocab.actions)), np.zeros(len(vocab.roles), int))
            if label == 1:
                people[ann_id][0][a] = 1
                people[ann_id][1][first_role[a]:first_role[a + 1]] = role_ids[1:, k]

    truth = {}
    for image_id, anns in instances.items():
        boxes = np.array([a["bbox"] for a in anns], np.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        labels = np.array([cat_to_idx[a["category_id"]] for a in anns], int)
        position = {a["id"]: i for i, a in enumerate(anns)}
        humans = np.flatnonzero(labels == PERSON)
        known = np.array([anns[h]["id"] in people for h in humans], bool)
        actions = np.zeros((len(humans), len(vocab.actions)), np.float32)
        objects = np.full((len(humans), len(vocab.roles)), -1, int)
        for row, h in enumerate(humans):
            if known[row]:
                acts, objs = people[anns[h]["id"]]
                actions[row] = acts
                objects[row] = [position.get(o, -1) if o else -1 for o in objs]
        truth[image_id] = dict(boxes=boxes, labels=labels, humans=humans, known=known,
                               actions=actions, objects=objects)
    return truth
