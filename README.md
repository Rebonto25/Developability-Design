# Developability-guided antibody design using FlashTAP

Code for *Developability-Guided Antibody Design Using FlashTAP* (Haque, Ellmen, Quast, Deane).

The paper is at NeurIPS 2026 workshops:

- GEM, Integrating Generative and Experimental Platforms for Biomolecular Design: https://openreview.net/forum?id=zfJKJVZXhf
- AI4DD, AI for Drug Discovery: Bridging the Translation Gap: https://openreview.net/forum?id=jJ0g0ebTS2

FlashTAP is a differentiable predictor of four Therapeutic Antibody Profiler (TAP) metrics: PSH, PPC,
PNC and SFvCSP. This repository uses it at the three points in an antibody design pipeline that the
paper studies:

| Stage | Method | Entry point |
|---|---|---|
| Post-hoc repair | GRCR and SCR | `scripts/run_repair_batch.py` |
| Fixed-backbone inverse folding | FlashTAP guidance inside AntiDIF | `scripts/run_antidif_gate_gradient_2x2.py` |
| De novo design | FlashTAP guidance inside Germinal | `germinal/` |

The paper evaluates every design with classical TAP, which is not part of this repository.

## Setup

Python 3.10 and a CUDA GPU.

```bash
pip install torch          # the build that matches your CUDA
pip install -e .
```

Then install FlashABB, which provides FlashTAP (https://github.com/oxpig/FlashABB). Inverse folding
also needs AntiDIF and its checkpoint in `external/AntiDIF`, and FAMPNN, whose PDB loader reads the
backbone:

```bash
git clone https://github.com/oxpig/AntiDIF external/AntiDIF   # includes AntiDIF_model.ckpt
pip install git+https://github.com/richardshuai/fampnn
```

Extracting the Fv and masking the CDRs needs ANARCI (https://github.com/oxpig/ANARCI) and its HMMER
dependency. ANARCI versions number some chains differently, which changes the Fv span and the CDR
mask; `data/published_natives_tuning.csv` holds the inputs the paper used.

Germinal has its own setup, described in `germinal/README.md`.

## Post-hoc repair (GRCR and SCR)

The driver loads FlashTAP once and runs a shard of a panel. It writes one JSON file per antibody, and
a rerun skips antibodies that already have one.

```bash
python scripts/run_repair_batch.py --method grcr --region full --panel PAPER34 \
    --natives-csv data/published_natives_tuning.csv --device cuda --out-dir runs/grcr_full
python scripts/merge_repair_batch.py runs/grcr_full runs/grcr_full.csv
```

- `--method` takes `grcr` or `scr`.
- `--region full` makes the whole Fv mutable. `--region framework` locks the CDRs.
- The stopping threshold defaults to the paper's values: P_any below 0.1 for GRCR and below 0.05 for
  SCR.
- Split a panel across GPUs with `--shard i --nshards n`.
- The published runs used CPUs. On a GPU most antibodies give the identical design, but floating-point
  differences can flip a near-tied choice late in a search and give a different, equally good design.
  `--device cpu` reproduces the published designs exactly.

`data/` holds the paper's inputs:

- `paper_panel_34.txt` lists the 34 antibodies of the evaluation panel. `--panel PAPER34` uses it.
- `published_natives_tuning.csv` holds the exact native sequences the published runs started from.
  Extracting them again from the PDB files can give slightly different inputs, so use this file to
  reproduce the paper.
- `panels.json` holds the deduplicated tuning, holdout and inverse-folding panels.

## Inverse folding (AntiDIF)

The paper's setting is argmax decoding, 30 seeds, guidance strength 0.5, native CDRs fixed and no
acceptance gate:

```bash
python scripts/run_antidif_gate_gradient_2x2.py --backbone path/to/antibody.pdb \
    --decode argmax --arms unguided,grad_only --n-draws 30 --guidance-strength 0.5 \
    --out runs/antidif.csv
```

The script writes every draw. For each antibody and arm, the paper keeps the draw with the lowest
FlashTAP risk.

The default batch of 30 draws does not fit on a 24 GB GPU. On such GPUs, add `--batch-size 10`.
Each argmax draw depends only on its seed, so the batch size does not change the designs.

## De novo design (Germinal)

`germinal/` adds FlashTAP as a third gradient during Germinal's hallucination, merged with the
AlphaFold and language-model gradients by PCGrad. It consists of patches against Germinal commit
`1e1c1a5`, the `germinal_tap` package and a run config. See `germinal/README.md`.

## Layout

```
src/developable_design/   FlashTAP wrapper and differentiable losses, TAP thresholds,
                          AntiDIF guidance, CDR masking and numbering
scripts/                  GRCR, SCR and the repair driver; the AntiDIF runner
germinal/                 FlashTAP integration for Germinal
data/                     panels and native sequences used in the paper
tests/                    unit tests
```

## Tests

```bash
PYTHONPATH=src:scripts pytest tests
cd germinal && PYTHONPATH=src pytest tests
```

## Licence

MIT, see `LICENSE`. This repository does not include Germinal, AntiDIF, FlashABB or FAMPNN; install
them under their own licences. Short portions of Germinal (https://github.com/SantiagoMille/germinal,
Apache License 2.0) appear, modified, in `germinal/patches/` and in the guidance-ramp logic of
`germinal/src/germinal_tap/config.py`. Those portions remain under the Apache License 2.0.
`germinal/third_party/ipsae.py` is the ipSAE script by Roland Dunbrack
(https://github.com/DunbrackLab/IPSAE), included under its MIT licence with its header intact.

## Citation

Until the arXiv version is posted, cite the GEM workshop paper:

```bibtex
@inproceedings{haque2026flashtap,
  title     = {Developability-Guided Antibody Design Using {FlashTAP}},
  author    = {Haque, Rebonto and Ellmen, Isaac and Quast, Nele P. and Deane, Charlotte M.},
  booktitle = {NeurIPS 2026 Workshop on Integrating Generative and Experimental
               Platforms for Biomolecular Design (GEM)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=zfJKJVZXhf}
}
```
