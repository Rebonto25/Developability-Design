# FlashTAP guidance for Germinal

This folder adds FlashTAP as a third gradient during Germinal's hallucination
(Mille-Fragoso et al., bioRxiv 2025). Germinal already combines an AlphaFold structural gradient with an
antibody language-model gradient using PCGrad. Here, the FlashTAP developability gradient is rescaled to
the norm of that merged gradient and combined with both by a three-way PCGrad. Its weight ramps up over
the logits stage and stays fixed in the softmax stage. The final search stage is gradient-free.

```
src/germinal_tap/    the FlashTAP head, gradient merge, config and scoring
patches/             edits applied to the Germinal checkout (001-006)
configs/run/         scfv_tap.yaml, the run config used in the paper
third_party/         the ipSAE script that patch 006 installs
tools/               apply_patches.py
tests/               unit tests
```

## Setup

1. Clone Germinal at the commit the paper used and follow its own installation instructions:

   ```bash
   git clone https://github.com/SantiagoMille/germinal upstream/germinal
   git -C upstream/germinal checkout 1e1c1a5
   ```

2. In the Germinal environment, install FlashABB (https://github.com/oxpig/FlashABB), then this
   package and the repository's core package, which provides the FlashTAP wrapper and losses:

   ```bash
   pip install -e .. -e .
   ```

3. Apply the patches. They are idempotent and check each anchor, so they fail loudly if the upstream
   code has moved:

   ```bash
   python tools/apply_patches.py
   python tools/apply_patches.py --check
   ```

Patches 001-003 attach the FlashTAP head to the hallucination loop. 004 copies `scfv_tap.yaml` into
Germinal's configs. 005 makes the Chai import lazy. 006 fixes interface scoring that the paper's
runs depended on:

- Germinal calls an `ipsae` executable that its installation does not provide, so ipSAE, pDockQ2 and
  LIS silently come out as zero. 006 installs the ipSAE script and calls it directly.
- Protenix does not write its PAE matrix unless asked, which also zeroes ipSAE. 006 passes
  `--need_atom_confidence True`.
- Newer PyRosetta needs a `DockingPartners` object in the interface analyser.

## Running

From `upstream/germinal`, with FlashTAP guidance:

```bash
python run_germinal.py run=scfv_tap target=pdl1 filter/initial=scfv_pdl1 filter/final=scfv_pdl1
python run_germinal.py run=scfv_tap target=il3  filter/initial=scfv_pdl1 filter/final=scfv_pdl1
```

The unguided baseline is stock Germinal with the same structure model and filters:

```bash
python run_germinal.py run=scfv_pdl1 target=pdl1 structure_model=protenix \
    filter/initial=scfv_pdl1 filter/final=scfv_pdl1
python run_germinal.py run=scfv_pdl1 target=il3 structure_model=protenix \
    filter/initial=scfv_pdl1 filter/final=scfv_pdl1
```

Pass the filter settings explicitly. Germinal's defaults are the VHH filters. The paper used the
`scfv_pdl1` filters for both targets. Germinal's stock scFv run configs for PD-L1 and IL-3 hold
identical values, so `scfv_tap` and `scfv_pdl1` serve both targets, and the hotspots come from the
target config.

The FlashTAP settings are in the `tap:` block of `configs/run/scfv_tap.yaml`:

- `tap_scale` is the ramp, `[0.0, 0.15, 0.3, 1.0]`.
- `tap_temp` is 0.6.
- `tap_refold_every` is 10.
- `tap_merge` is `pcgrad`.
- Per-metric targets come from a joint budget of P(any flag) ≤ 0.05.

## Tests

```bash
PYTHONPATH=src pytest tests
```
