# Reproducing Layered Diffusion Brushes (ICCV 2025)

A reimplementation of Gholami and Xiao, *Streamlining Image Editing with Layered Diffusion Brushes* (ICCV 2025, arXiv 2405.00313).

The project has two parts.

The single-edit part covers the core algorithm, the BLD and BrushNet baselines, the metrics, Table 1 and RQ1. Results are in [reports/README.md](reports/README.md).

The layered part covers the layer system, the editor UI, the MagicBrush data, RQ2 and RQ3. The code is described in [layered/README.md](layered/README.md) and the results are in [reports_layered/README.md](reports_layered/README.md).

The submitted course report (CVPR template, PDF and LaTeX source) and the supplementary material (ZIP) are in [final_submission/](final_submission/). In the extracted supplement, `python check.py` recomputes the reported counts from saved scores and should print exactly `expected.txt`.

| Research question | Topic |
|---|---|
| RQ1 | Denoising steps n and brush strength α needed for different types of edits |
| RQ2 | Retention of later layers after an earlier layer is hidden or revised |
| RQ3 | Time saved by reusing cached intermediate states |

The detailed documents linked from this page are written in Chinese.

---

## Installation

Requires Linux, an NVIDIA GPU with a CUDA 12.x driver, and conda.

```bash
git clone https://github.com/VicsonPeng/ldb_repro.git
cd ldb_repro
conda create -p ./.conda python=3.11 -y      # environment inside the repo, ignored by git
conda activate ./.conda
pip install -r requirements.txt              # torch 2.6.0 (CUDA 12.4 build), diffusers 0.32.2, etc.; all versions pinned
```

Run all commands below from the repo root with the environment active. Models are downloaded automatically on first use.

## Check the setup

```bash
python -m pytest tests -q -p no:cacheprovider -W ignore            # core
python -m pytest layered/tests -q -p no:cacheprovider -W ignore    # layer system and editor
```

The 32 core tests compare our implementation with diffusers, torchmetrics and the official PIE-Bench code. [docs/TESTS.md](docs/TESTS.md) explains what each one verifies.

## Run the layer demo

```bash
python scripts/demo_layers.py
```

The demo generates a beach, adds a boat (layer 1), adds rocks (layer 2), hides layer 1, then revises layer 1 into a red fishing boat. Images are saved to `out/demo_layers/` and the time of each step is printed. The result should look like this:

![demo](docs/img/demo_layers.png)

This script is a minimal example of layer operations. The full layer system is described in [layered/README.md](layered/README.md).

## Run the editor

```bash
python -m layered.ui.server
```

Open http://localhost:7860 in a browser. If the server runs on another machine, forward the port first with `ssh -L 7860:localhost:7860 <host>`.

1. Enter a prompt and click Generate, or click Upload to use your own image. For an upload, the prompt should describe the image.
2. Click Create New Layer and enter what to add or change in Regen Prompt.
3. Click or drag on the image to place the box mask. To paint a mask instead, turn on Use Custom Mask.
4. Adjust Brush Strength (α), Regen Steps (n) and Regen Seed. We recommend n = 18 and α = 0.5 as a starting point. For uploaded images or overlapping layers, α around 1.0 often works better.
5. Add more layers, or hide, revise, reorder and delete existing ones. Later layers are rebuilt automatically.

## Use it from Python

```python
import numpy as np
from ldb import LDBEditor, EditParams

ed = LDBEditor()                                         # DreamShaper 7 + DDIM, N = 25 steps, 512×512, fp16
base = ed.generate("photo of a beach", seed=0)           # text to image; for a real photo use ed.invert(pil_image, "prompt describing the photo")

mask = np.zeros((512, 512), np.float32)
mask[250:340, 60:260] = 1                                # 1 = region to edit, 0 = keep unchanged

L1 = EditParams(mask=mask, prompt="a white sailing boat on the sea", seed=3, strength=0.75, n=18)
out = ed.edit(base, L1)                                  # returns a new EditState; base itself is not modified
out.image.save("boat.png")
print(out.info["sec"], out.info["reinverted"])           # seconds for this edit; whether it triggered a re-inversion

mask2 = np.zeros((512, 512), np.float32)
mask2[380:500, 330:500] = 1
L2 = EditParams(mask=mask2, prompt="a pile of large rocks on the beach", seed=5, strength=0.5, n=13)
states = ed.apply_layers(base, [L1, L2])                 # applies the layers in order and returns the state after each one
```

[docs/API.md](docs/API.md) covers all parameters, the timing fields in `info`, layer semantics, and where to rebuild from when a layer is hidden, deleted or revised.

## Prepare the datasets

The demo and the editor need no dataset. The experiments use PIE-Bench for single edits and MagicBrush for layered edits.

For PIE-Bench, follow [data/README.md](data/README.md) and place the files as below:

```
data/PIE-Bench/mapping_file.json
data/PIE-Bench/annotation_images/
```

For MagicBrush, download the dev and test splits:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('osunlp/MagicBrush', repo_type='dataset', local_dir='data/MagicBrush', allow_patterns=['data/test-*', 'data/dev-*', '*.json'])"
```

## Reproduce the experiments

### Recompute RQ2 and RQ3 from saved scores

```bash
bash scripts/recompute_layered.sh
```

This rebuilds the tables and figures in [reports_layered/](reports_layered/README.md) from the scores included in the repo. It needs no GPU, model or dataset.

### Table 1 and RQ1

```bash
python scripts/tune_alpha.py --n 8
python scripts/tune_alpha.py --n 18 --alphas 0.25,0.5,0.75,1,1.25 --out results/tune_n18
bash scripts/run_all.sh
```

The first two commands create the tuning grids that `run_all.sh` needs. The script then runs the edits, the VLM judge and the analysis. Results are saved in `results/` and logs in `logs/`.

ImageReward, HPS v2 and the final combined tables come from `scripts/run_final.sh`, which needs a second environment. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the setup.

### RQ2 and RQ3

```bash
bash scripts/run_layered.sh          # both
bash scripts/run_layered.sh rq2      # layer retention only
bash scripts/run_layered.sh rq3      # timing only, use an idle GPU
```

Each run edits the images, judges them with the VLM and computes the statistics. Results are saved in `results/rq2_final` and `results/rq3_final`.

## Evaluation and shared settings

Using the evaluator:

```python
from ldb.metrics import Evaluator
ev = Evaluator()
m = ev(src_img, edit_img, mask, src_prompt, tgt_prompt)
# fields of m: CS, CS_L, CS_D, LPIPS_bg (×100), PSNR_bg, margin, success
```

### Fixed settings

| Item | Value |
|---|---|
| Backbone | `Lykon/dreamshaper-7`, fp16, 512×512 |
| Scheduler | DDIM, eta = 0, N = 25, CFG = 7.5 |
| Inversion | DDIM inversion (the paper uses Direct Inversion; see [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md) for the difference) |
| Seed | Each layer has its own `seed`; the same parameters and seed give identical results |
| Metrics | `ldb/metrics.py` (CLIP ViT-L/14, LPIPS squeeze, PSNR) |
| Hardware | Table 1 and RQ1 were timed on an RTX 4090, RQ3 on an RTX 2080 Ti; the two are not directly comparable |

## Results

### Table 1 and RQ1: single edits

All numbers, figures and example images are in [reports/README.md](reports/README.md). Main results on 620 PIE-Bench images:

| | Strict success | ImageReward ×100 | Background LPIPS ×100 | Seconds per edit |
|---|---|---|---|---|
| BLD | 0.68 | 73.9 | 2.06 | 0.67 |
| BrushNet | 0.70 | 82.5 | 3.29 | 0.96 |
| LDB, n = 8, α = 0.5 (the paper's step count for timing) | **0.08** | 13.6 | 2.08 | 0.24 |
| LDB, n = 18, α = 0.5 | 0.49 | 67.8 | 2.28 | 0.48 |
| *LDB, as reported in the paper* | – | *86.0* | *1.91* | *0.25* |

At n = 8 we could not reproduce the paper's edit quality. Background preservation and speed are close to the paper, but most edits barely change the image. The paper states n = 8 for timing only and does not give the step count behind its quality scores. LDB becomes usable at n = 18, but still trails BLD and BrushNet on the same backbone.

For RQ1, success depends mainly on n. It reaches 0.60 at n = 23, α = 0.5, and at most 0.205 at n = 8. The best α at every n is 0.5 or 0.75, and larger masks fail more often.

### RQ2: layer retention

We selected 35 two-layer edits from MagicBrush (18 with overlapping masks, 17 without) and ran 3 seeds each at n = 18, α = 0.5. For overlapping masks we compare two policies. Auto re-inverts the current output before the next edit, and Cache reuses the stored states. Without overlap the two give identical results, so they are listed once.

Automated judgments by the VLM:

| | Overlapping, Auto | Overlapping, Cache | Separate |
|---|---|---|---|
| Layer 2 succeeds initially | 12/54 | 16/54 | 21/51 |
| Layer 2 retained after revising layer 1 (if initially successful) | 6/12 | 14/16 | 21/21 |
| Both layers correct after revision | 8/54 | 5/54 | 14/51 |

Human check on 20 cases with 30 distinct outputs:

| Outcome | Result |
|---|---|
| Layer 1 disappears when hidden (if initially successful) | 21/22 |
| Layer 2 succeeds initially | 15/30 (50%) |
| Layer 2 retained after revising layer 1 (if initially successful) | 12/15 (80%) |
| Both layers correct after revision | 10/30 (33%) |

Most layer 2 failures come from the initial generation rather than the rebuild. Of the 17 layer 2 failures after revision, 14 had already failed before it.

Auto is not clearly better than Cache. Its rate of getting both layers correct is 5.6 percentage points higher, but the 95% interval, −3.7 to 16.7, includes zero. The VLM agreed with the human reviewer on 162 of 210 checks (77%, κ = 0.54).

The reviewer labelled 40 outputs. In the 10 separate cases Auto and Cache produce the same output, so we count each pair once here, leaving 30. The [detailed report](reports_layered/README.md) lists all 40.

### RQ3: time saved by caching

Cumulative seconds for a sequence of operations on an RTX 2080 Ti, including the initial inversion:

| Scenario | Method | 1 edit | 5 edits | 10 edits | 20 edits |
|---|---|---|---|---|---|
| Retry one layer | Reuse cached states | 3.08 | 9.50 | 18.06 | **34.89** |
| | Re-invert every time | 3.03 | 15.23 | 30.45 | 60.90 |
| | BLD | 2.14 | 10.83 | 21.68 | 43.42 |
| Add overlapping layers | Cache | 3.08 | 9.34 | 17.19 | **33.13** |
| | Auto | 3.12 | 15.09 | 30.11 | 61.89 |
| | Re-invert every time | 3.64 | 17.77 | 33.77 | 64.99 |
| | BLD | 2.18 | 10.98 | 22.00 | 44.07 |

Over 20 retries of one layer, reusing cached states saves 42.7% compared with re-inverting every time, with savings from the 2nd attempt. Compared with BLD it saves 19.6%, breaking even at the 4th attempt.

When adding 20 overlapping layers, Cache saves 49.0% but Auto only 4.8%. Auto is also 17.83 seconds slower than BLD.

Earlier layers cost more to revise. In a stack of 20 overlapping layers, revising the first, middle or last layer takes 61.12, 29.24 or 1.74 seconds with Auto, and 31.24, 15.63 or 1.59 seconds with Cache.

![Cumulative seconds in the three scenarios](reports_layered/figures/time.png)

Methods, full statistics and limitations are in [reports_layered/README.md](reports_layered/README.md).

### Known limitations

Details are in [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md).

- Colored speckles appear when α is too large or n is too small.
- A large α also shifts colors slightly outside the mask (about 3–8/255). The latents outside the mask are unchanged, and the shift comes from the VAE decoder.
- Inverting and reconstructing a real photo changes the background by about 4/255, an inherent error of DDIM inversion.
- Success is judged by a VLM (`success_strict`). It agrees well with human labels on RQ1 (κ = 0.82) and moderately well on Table 1 (κ = 0.63), where it passes some failed edits.

## Repository layout

```
ldb/
  editor.py            LDBEditor / EditParams / EditState: generation, inversion, caching of Z_r and Z_b, brush edits, layer chaining
  baselines.py         BLD (same backbone) and full_regen (the regenerate-everything reference in RQ3)
  brushnet_baseline.py BrushNet (same backbone; code from IOPaint, Apache-2.0, see brushnet_src/LICENSE)
  metrics.py           CS / CS-L / CS-D / background LPIPS and PSNR / CLIP margin
  vlm_judge.py         edit success judge (Qwen2.5-VL-7B)
  pie_bench.py         PIE-Bench loader and fixed splits (tune 20 / pilot 60 / final 620)
  datasets.py          dataset entry point (pie; toy is only for testing scripts)
scripts/
  demo_layers.py       layer demo
  tune_alpha.py        choose α on the tune split
  run_table1.py        Table 1: LDB vs BLD vs BrushNet
  run_rq1.py           RQ1: n × α × task type
  judge_vlm.py         add VLM judgments to any results CSV
  review_server.py     local review page: compare source and edit, filter, label by hand (saved to results/human_labels.csv); blind mode computes κ
  summarize_table1.py  summarize Table 1
  analyze_rq1.py       RQ1 tables, heatmaps and statistical tests
  select_adaptive_n.py choose (n, α) per task group on the RQ1 pilot
  clip_b_metrics.py    CS with CLIP ViT-B/16 (same scale as the paper)
  quality_metrics.py   ImageReward, HPS v2, aesthetic score (runs in .venv_metrics)
  report_table1.py     Table 1 side by side with the paper
  judge_agreement.py   human labels vs automated judges (κ)
  run_all.sh, run_final.sh  GPU queue for all Table 1 and RQ1 experiments
  make_report.py       collect results/ into reports/
  run_layered.sh       run the RQ2 and RQ3 experiments
  recompute_layered.sh rebuild the RQ2 and RQ3 tables and figures from saved scores
tests/                 32 tests (docs/TESTS.md)
docs/
  API.md               interface, layer semantics, timing fields, recommended parameters
  IMPLEMENTATION_NOTES.md  choices where the paper is unclear, baseline and metric definitions, VLM calibration
  TESTS.md             what each test verifies, with measured values
  EXPERIMENTS.md       steps, settings and actual cost of the Table 1 and RQ1 experiments
layered/               layer system, editor UI, MagicBrush loader, and the RQ2/RQ3 cases, scripts and tests
reports_layered/       RQ2 and RQ3 results: report, data CSVs, tables, figures
reports/               Table 1 and RQ1 results: data CSVs, tables, figures, example images (tracked in git)
final_submission/      submitted CVPR report (PDF, LaTeX source) and supplementary ZIP
data/                  datasets (not in git)
out/, results/         raw outputs and all images (not in git, can be regenerated; index in reports/README.md)
```
