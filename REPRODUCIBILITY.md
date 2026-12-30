# Running and retraining

Use Python3.9–3.12 in a new environment. From this folder:

```
python -m pip install -r requirements.txt
python Scripts/run_all.py
python Scripts/train_models.py --verify
python Scripts/audit_toy_run_selection.py
```

`run_all.py` regenerates main Results Figures2–8, the archived introductory schematic, and two ICA controls. Figure8 is supplied as separate architecture (`08a`) and results (`08b`) components, as previously assembled for the manuscript. The scripts work from any working directory. Numerical outputs and validation logs go to `results/`. No original project path or external data folder is needed.

Figure rendering retains the approved Matplotlib layout snapshots in `data/layouts/`. This preserves the manuscript’s accumulated spacing, fonts, colors, schematic assets and annotations. Scientific calculations live in `mstd/analysis.py`, `mstd/figures.py`, and `mstd/comparisons.py`; key calculated arrays are checked against the approved panels. Matplotlib3.9.4 is pinned because serialized layouts are version-sensitive. Every plotted array is also exported without pickle in `data/panel_data/`. Load only the layout snapshots supplied here. Helvetica is used when installed; Matplotlib can substitute another sans-serif font on systems without it. No proprietary font files are distributed.

Training is deliberately separate from reproducing figures, which use the provided manuscript fits. Full training can be expensive (6000 × 18000 MT matrices, fourteen64-component fits per condition). It writes new results and does not overwrite the supplied fits:

```
python Scripts/train_models.py --model all --algorithm both --runs 14 --samples 6000 --components 64
python Scripts/train_toy_models.py
```

`train_models.py` fits NMF and ICA. ICA-ReLU uses the positive part of each ICA mixing basis before projection; signed ICA uses the same learned mixing basis without that rectification. It is not a separately trained ICA. The default consumes the exact supplied heading/speed/rotation draws. `mstd.training.resample_headings` provides optional new draws from the same prior family, and explicitly does not replace manuscript draws. `--verify` regenerates optic flow and MT and validates projections of all supplied fitted weights.

The toy trainer uses the exact retained source-run indices by default. `--all-runs` trains all26 circle/ellipse or100high-aspect ellipse candidates instead. `audit_toy_run_selection.py` independently reproduces the archival selection from the supplied candidate response pools and saved numerical thresholds. The figure therefore does not represent an unfiltered fourteen-run ensemble. Every excluded run and response maximum is reported. The 2D toy model uses sixteen runs,1024 units; its current geometry is(11.5,4.5,11.56). Refit outputs are stored under `results/retrained_toy/`; the supplied pooled responses remain unchanged.

All runnable code and numerical support modules are included in `Scripts/` and `mstd/`. The two numerical support modules in `mstd/` preserve the original FWHM and toy-model algorithms. Main scripts include methods docstrings and explicit source filenames. `data/SOURCE_MANIFEST.json` and `FILE_MANIFEST.json` record source and package checksums. Historical source-script copies have been removed; reproduction and training do not depend on an archived-code directory.

For reuse of the measurements, start with `data/neural/` (trial-rate tables, native mean responses, periodic15-degree grids, width/preference workbook), `data/models/` (fits, responses and exact training draws), `data/behavior/` (derived directions/speeds, histograms and training PDF), and `data/toy/` (fitted response pools and selection audit inputs). Spikes have already been converted to trial counts/rates; raw .mat recording files are not required to reproduce the submitted figures.
