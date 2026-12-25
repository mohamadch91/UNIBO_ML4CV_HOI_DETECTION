"""Error analysis and figures for the notebook."""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from torchvision.ops import box_iou

from data import image_path
from model import NO_OBJECT

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 110})

CORRECT = "correct"
ERRORS = ("wrong verb", "wrong object", "missed the empty object", "no such person")


def judge_predictions(outputs, truth, vocab, threshold=0.3):
    """Labels every prediction whose confidence is at least `threshold`.

    correct                  the person performs the action on this object (or on no visible object)
    wrong verb               the person exists but does not perform the action
    wrong object             the action is right but it is linked to another object, or to none
    missed the empty object  the action is right, but its object is not visible and one was predicted
    no such person           the human box overlaps no annotated person

    People without V-COCO labels are skipped, as in the evaluator. Unlike the evaluator, a second
    detection of the same interaction is not counted as an error.
    """
    rows = []
    for image_id, out in outputs.items():
        gt = truth[image_id]
        confidence = (out["h_score"] * out["o_score"])[:, None] * out["roles"]
        boxes = torch.from_numpy(gt["boxes"])
        for t, r in np.argwhere(confidence >= threshold):
            row = dict(image_id=image_id, role=int(r), score=float(confidence[t, r]),
                       human=out["human_box"][t],
                       object=None if out["cls"][t] == NO_OBJECT else out["object_box"][t])
            iou = box_iou(torch.from_numpy(row["human"])[None], boxes[gt["humans"]])[0]
            person = int(iou.argmax()) if len(iou) else -1
            if person < 0 or iou[person] < 0.5:
                verdict = "no such person"
            elif not gt["known"][person]:
                continue
            elif not gt["actions"][person, vocab.roles[r][0]]:
                verdict = "wrong verb"
            else:
                target = gt["objects"][person, r]
                if target < 0:
                    verdict = CORRECT if row["object"] is None else "missed the empty object"
                else:
                    hit = row["object"] is not None and box_iou(
                        torch.from_numpy(row["object"])[None], boxes[target][None]).item() >= 0.5
                    verdict = CORRECT if hit else "wrong object"
            rows.append(dict(row, verdict=verdict, person=person))
    return sorted(rows, key=lambda x: -x["score"])


def missed_interactions(judged, truth, vocab):
    """Annotated (human, object, role) triplets that no confident prediction found."""
    found = {(j["image_id"], j["person"], j["role"]) for j in judged if j["verdict"] == CORRECT}
    missed = []
    for image_id, gt in truth.items():
        for person, r in np.argwhere(gt["objects"] >= 0):
            if (image_id, person, r) not in found:
                missed.append(dict(image_id=image_id, role=int(r), score=None, verdict="missed",
                                   human=gt["boxes"][gt["humans"][person]],
                                   object=gt["boxes"][gt["objects"][person, r]]))
    return missed


def pick(rows, n, keep=lambda row: True):
    """The first n rows that satisfy `keep`, with no image and no role shown twice."""
    images, roles, chosen = set(), set(), []
    for row in rows:
        if len(chosen) < n and row["image_id"] not in images and row["role"] not in roles and keep(row):
            chosen.append(row)
            images.add(row["image_id"])
            roles.add(row["role"])
    return chosen


def show_triplets(rows, images, vocab, columns=4):
    """Draws one triplet per panel: human in blue, object in orange, joined by a line."""
    if not rows:
        print("No example of this kind.")
        return
    lines = int(np.ceil(len(rows) / columns))
    fig, axes = plt.subplots(lines, columns, figsize=(3.6 * columns, 3.5 * lines), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        ax.imshow(Image.open(image_path(images[row["image_id"]])).convert("RGB"))
        centers = []
        for box, color, style in ((row["human"], BLUE, "-"), (row["object"], ORANGE, "--")):
            if box is None:
                continue
            x1, y1, x2, y2 = box
            for width, edge in ((4.5, "white"), (2.2, color)):  # white outline keeps it readable
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=width, ec=edge,
                                       ls=style if edge == color else "-"))
            centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
        if len(centers) == 2:
            ax.plot(*zip(*centers), color="white", lw=3)
            ax.plot(*zip(*centers), color=INK, lw=1.2, marker="o", ms=4)
        score = "" if row["score"] is None else f"  {row['score']:.2f}"
        empty = " (no object)" if row["object"] is None else ""
        ax.set_title(f"{vocab.role_names[row['role']]}{empty}{score}\n{row['verdict']}", fontsize=9)
    fig.tight_layout()
    plt.show()


def bar_chart(names, values, title, xlabel, errors=None, fmt="{:.1f}", color=BLUE):
    """Horizontal bars with the value written at the end of each bar."""
    fig, ax = plt.subplots(figsize=(7.5, 0.27 * len(names) + 1.1))
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, height=0.68, color=color, xerr=errors, error_kw=dict(ecolor=INK, lw=1.2, capsize=3))
    offset = np.zeros(len(names)) if errors is None else np.asarray(errors)
    span = max(np.max(np.asarray(values) + offset), 1e-6)
    for yi, value, extra in zip(y, values, offset):
        ax.text(value + extra + span * 0.012, yi, fmt.format(value), va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.set_xlim(0, span * 1.12)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    plt.show()


def loss_curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9))
    for ax, key in zip(axes, ("role_loss", "action_loss")):
        ax.plot([h["epoch"] for h in history], [h[key] for h in history], color=BLUE, lw=2)
        ax.set(title=key.replace("_", " ").capitalize(), xlabel="epoch", ylim=(0, None))
    fig.tight_layout()
    plt.show()


def verdict_counts(judged):
    counts = Counter(j["verdict"] for j in judged)
    return {k: counts.get(k, 0) for k in (CORRECT, *ERRORS)}


def pair_recall(detections, truth, select):
    """Share of annotated people, and of annotated (human, object) pairs, that the candidates cover.
    No interaction head can find a pair that is missing here, so this is an upper bound on recall."""
    people = pairs = people_found = pairs_found = 0
    for image_id, gt in truth.items():
        humans, _, objects, _, _, _ = select(detections[image_id])
        boxes = torch.from_numpy(gt["boxes"])

        def covered(i, candidates):
            return len(candidates) > 0 and bool(box_iou(boxes[i][None], candidates).max() >= 0.5)

        for person in np.flatnonzero(gt["known"]):
            ok = covered(gt["humans"][person], humans)
            people, people_found = people + 1, people_found + ok
            for o in gt["objects"][person]:
                if o >= 0:
                    pairs, pairs_found = pairs + 1, pairs_found + (ok and covered(o, objects))
    return people_found / people, pairs_found / pairs
