"""Ablation studies and final training. Results go to results/, weights to weights/.

    python experiments.py ablation                  every variant below, three seeds each
    python experiments.py ablation context_clip 0   one variant and one seed
    python experiments.py final                     train the chosen design on train + val

Ablations train on train and are compared on val. The test split is not used here: only main.ipynb
runs on it, with the final weights. Finished ablation runs are skipped, so you can stop and resume.
"""
import json
import sys

from data import WORK, load_vocabulary
from engine import evaluate, predict, save_head, to_detections, train

VARIANTS = {
    "context_clip": dict(features="clip", layers=2),      # full model
    "pair_clip": dict(features="clip", layers=0),         # ablation 1: no decoder
    "context_dinov2": dict(features="dinov2", layers=2),  # ablation 2: other pretrained backbone
}
SEEDS = (0, 1, 2)
EPOCHS = 12
CHOSEN = "context_clip"  # change this if the validation results favour another variant
RESULTS, WEIGHTS = WORK / "results", WORK / "weights"


def ablation(name, seed):
    path = RESULTS / f"{name}_seed{seed}.json"
    if path.exists():
        print(f"{path.name} already exists, skipping")
        return
    print(f"== {name}, seed {seed}")
    vocab, variant = load_vocabulary(), VARIANTS[name]
    model, history = train(split="train", seed=seed, epochs=EPOCHS, **variant)
    scores = evaluate(to_detections(predict(model, variant["features"], "val"), vocab), "val")
    params = sum(p.numel() for p in model.parameters())
    path.write_text(json.dumps(
        dict(name=name, seed=seed, params=params, history=history, val=scores), indent=1))
    print({k: round(v["mAP"], 2) for k, v in scores.items()})


def final():
    variant = VARIANTS[CHOSEN]
    model, history = train(split="trainval", seed=0, epochs=EPOCHS, **variant)
    save_head(model, WEIGHTS / "interaction_head.pt", trained_on="trainval", history=history, **variant)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "final":
        final()
    elif len(sys.argv) > 2:
        ablation(sys.argv[2], int(sys.argv[3]))
    else:
        for variant_name in VARIANTS:
            for s in SEEDS:
                ablation(variant_name, s)
