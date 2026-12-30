# Representational Geometry of MSTd

Install: `python -m pip install -r requirements.txt`
Run: `python Scripts/run_all.py` → `Figures/` (PDF/SVG/PNG), `results/` (numbers/checks).

- `figure_02_*`: MSTd tuning, RDMs and centroid distances.
- `figure_03_*`: macaque heading statistics and neural FI.
- `figure_04_*`: optic flow → MT → MST overview.
- `figure_05_*`: forward/backward FI and preference tests.
- `figure_06_*`: full-space RDMs and similarity.
- `figure_07_*`: the three models’ tuning properties.
- `figure_08_*`: toy architecture, manifolds and geometry/allocation.
- `figure_01_*`: conceptual hierarchy schematic.
- `supplement_ICA_*`: ICA controls; `compare_models_to_data.py`: bootstrap comparisons.
- `train_models.py`: MT→MST training; `train_toy_models.py`: toy training.

Inputs are in `data/`; only derived macaque heading statistics are included. Figure scripts recalculate/check numerical results and use saved publication layouts.

The project's original source code is licensed under the [MIT License](LICENSE). Third-party code and datasets retain their respective licenses and usage terms.
