# WM_Occupancy_T3Former

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `prediction.world_dynamics` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 2/2 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI tracking LiDAR sequences, 0.5 s steps |
| Verdict | **pass** - converged, better than repeating the last scan |
| Metric | val IoU of occupied cells, 0.5-2 s ahead = **0.432** (reference: chance / trivial baseline = 0.3949) |
| Training loss, first 10 % → last 10 % | 0.83462 → 0.25601 |
| Compute | 0.908 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 2/2 pass |

![training loss](results/curve.png)

## Notes

T3Former (Xu et al. 2025): compact triplane representation, multi-scale temporal transformer that predicts the change of the triplanes step by step; per step [0.539, 0.449, 0.392, 0.349], reference [0.46, 0.401, 0.37, 0.349]; last scan moved with the ego motion 0.4406 (information); 976 train / 484 val windows, 12000 steps, batch 16; peak VRAM 12.3 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/seq4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/seq4.py --model t3former
python - <<'EOF'
import json; print(json.load(open("runs/seq4_t3former/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
