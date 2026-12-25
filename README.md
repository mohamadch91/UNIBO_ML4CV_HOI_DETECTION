# Human-Object Interaction Detection on V-COCO

A two-stage HOI detector. A frozen COCO detector (RT-DETR R101) finds people and objects, a frozen CLIP
encoder describes the image, and a small transformer trained here decides which actions connect each
(human, object) pair. The assignment text is in [ASSIGNMENT.md](ASSIGNMENT.md).

**Status:** the code has only been run on a sample of 64 images per split, so there are no real results
yet. The scores now shown in `main.ipynb` come from that sample and mean nothing.

## Files

| File | Content |
|---|---|
| `main.ipynb` | explanations, tables, figures, test results |
| `data.py` | reads the V-COCO annotations |
| `extract.py` | runs the frozen detector and image encoders once and stores their outputs |
| `model.py` | the interaction head (the trained part) and its loss |
| `engine.py` | candidate pairs, training targets, training loop, inference, evaluation |
| `experiments.py` | ablation studies and final training |
| `analysis.py` | error analysis and figures |
| `eval_vcoco.py` | evaluator provided with the assignment, unchanged |
| `weights/interaction_head.pt` | final weights, created by step 5 |

## Setup (runs locally; tested on an Apple M4 Pro with 24 GB, Python 3.10)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the [V-COCO dataset](https://www.kaggle.com/datasets/edoardomerli/v-coco) and unzip it into
`data/`, so that `data/images/` and `data/annotations/` exist. The pretrained networks (about 3 GB) are
downloaded into `.cache/` at first use.

## Try it on a sample first

With `HOI_SAMPLE=64` every command uses 64 images per split and writes to `sample_run/`, so it never
touches the real outputs.

```bash
export HOI_SAMPLE=64
python extract.py detector trainval
python extract.py clip trainval
python experiments.py ablation context_clip 0
unset HOI_SAMPLE
```

## Full run

Run the steps in this order. Check first that sample mode is off: `echo $HOI_SAMPLE` must print nothing.
The times are for the M4 Pro. Those marked * are estimates.

| Step | Command | Time |
|---|---|---|
| 1. Detect people and objects | `python extract.py detector trainval` | 9 min |
| 2. CLIP features | `python extract.py clip trainval` | 7 min |
| 3. DINOv2 features (ablation 2) | `python extract.py dinov2 trainval` | 8 min* |
| 4. Ablations, 3 variants x 3 seeds | `python experiments.py ablation` | 2 to 3 h* |
| 5. Final training on train + val | `python experiments.py final` | 20 to 40 min* |
| 6. Notebook | set `SAMPLE = 0` in `main.ipynb`, then run all cells | 20 min* |

* Step 4 can be stopped and started again: finished runs are skipped. To repeat a run, for example after
  changing the code, delete its file in `results/`.
* Before step 5, look at the validation results and set `CHOSEN` in `experiments.py`.
* Step 6 also extracts the test features. The files in `cache/` need about 18 GB in total.
* On a Mac, start a long command with `caffeinate -i` so that the computer does not go to sleep.

## Reproduce the inference only

With `weights/interaction_head.pt` in place, open `main.ipynb`, keep `TRAIN = False`, set `SAMPLE = 0` and
run all cells. Missing features are extracted automatically. The ablation tables also need the files in
`results/`.
