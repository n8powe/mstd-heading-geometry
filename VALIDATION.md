# Validation

All thirteen figure/analysis entry points completed from an independent working directory while reads from the original project were blocked. The scripts reproduced neural trial means, workbook conversion, periodic interpolation, FI, model preferred directions, tuning widths, RDMs, centroid distances, and the archived toy-run selections. See `results/RUN_LOG.json` and per-figure validation logs.

Every provided NMF/ICA basis was projected through regenerated flow and MT inputs. Maximum relative response error was 2.8e-08, consistent with saved float32 weights. One full64-unit training realization from each of the four toy conditions was independently rerun; relative errors were below3e-12. Short128-sample NMF/ICA smoke tests also executed; their intentionally low iteration caps are not converged manuscript models.

The full fourteen-run flow-trained ensembles were reused, not retrained for this packaging task. Their training code, exact draws, fitted weights and convergence metadata are supplied. Generated outputs are PDF,SVG and PNG. A contact sheet was visually inspected; publication layouts retain the approved spacing and font changes.

The full script suite and fitted-basis verification also passed after copying to Desktop, with the original-project read block still active. See `results/DESKTOP_RUN.log`.

On December 30, 2026, the 89 archived source scripts were removed. All thirteen reproduction/analysis scripts, saved-basis verification, brief NMF/ICA training runs for each model condition, and one toy-model training run per condition passed with the archive physically absent and reads of original-project/Desktop sources blocked. See `results/ARCHIVE_FREE_VALIDATION.json`.
