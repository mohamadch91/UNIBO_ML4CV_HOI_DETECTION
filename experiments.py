"""Ablation studies and final training. Results go to results/, weights to weights/.

    python experiments.py ablation context_clip 0     train on train, evaluate on val (name, seed)
    python experiments.py final                       train the chosen design on train + val

The test split is not used here: only main.ipynb runs on it, with the final weights.
"""
import json
import sys

from data import ROOT, load_vocabulary
from engine import evaluate, predict, save_head, to_detections, train

VARIANTS = {
    "context_clip": dict(features="clip", layers=2),      # full model
    "pair_clip": dict(features="clip", layers=0),         # ablation 1: no decoder
    "context_dinov2": dict(features="dinov2", layers=2),  # ablation 2: other pretrained backbone
}
EPOCHS = 12
CHOSEN = "context_clip"
RESULTS, WEIGHTS = ROOT / "results", ROOT / "weights"


def ablation(name, seed):
    vocab, variant = load_vocabulary(), VARIANTS[name]
    model, history = train(split="train", seed=seed, epochs=EPOCHS, **variant)
    outputs = predict(model, variant["features"], "val")
    scores = evaluate(to_detections(outputs, vocab), "val")
    params = sum(p.numel() for p in model.parameters())
    result = dict(name=name, seed=seed, params=params, history=history, val=scores)
    (RESULTS / f"{name}_seed{seed}.json").write_text(json.dumps(result, indent=1))
    if seed == 0:
        save_head(model, ROOT / f"cache/{name}_seed0.pt", trained_on="train", **variant)
    print(name, seed, {k: round(v["mAP"], 2) for k, v in scores.items()})


def final():
    variant = VARIANTS[CHOSEN]
    model, history = train(split="trainval", seed=0, epochs=EPOCHS, **variant)
    save_head(model, WEIGHTS / "interaction_head.pt", trained_on="trainval", **variant)
    (RESULTS / "final_history.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    if sys.argv[1] == "ablation":
        ablation(sys.argv[2], int(sys.argv[3]))
    else:
        final()
