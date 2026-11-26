# From Whole Slides to Risk

Code of team **Strix Aluco** for the [OWL: Observing What Models Learn](https://owl.grand-challenge.org) challenge
(CVPath workshop, WACV 2027): predicting the time to biochemical recurrence after radical prostatectomy from an H&E
whole-slide image, with an attribution map and a patient report that a pathologist can check.

## Method in short

1. **Patches and artefact filter.** Each slide is tiled inside the organizers' tissue mask at 0.5 µm/px into
   224 × 224 patches. Glass debris and surgical margin ink are removed by deciding on whole tissue pieces at low
   resolution (ink marks the resection margin, so the model must not see it). `owl/artefacts.py`
2. **Features.** Every patch is described by the frozen pathology foundation model UNI2-h (1,536 numbers).
   No fine-tuning, no stain normalization. `owl/features.py`
3. **Additive multiple instance learning.** Gated attention scales each patch embedding before a per-patch scoring
   head, so the patient's risk is **exactly the sum of the patch contributions** (Javed et al., NeurIPS 2022).
   Trained with a Cox loss (Breslow ties), 5 seeds averaged. `owl/mil.py`, `scripts/train_mil.py`
4. **Years and groups.** The risk percentile is converted into the restricted mean time without recurrence (up to
   11.2 years) and into low / medium / high groups (log-rank cut-offs, evaluated fold-wise). `scripts/calibrate.py`
5. **Heat map.** The contributions on the slide: the exported map shows the tissue that raises the risk above the
   slide's median patch. `owl/heatmap.py`
6. **Tissue types.** Patch features clustered without prior hypotheses into 16 types, named by reviewers with
   medical training from example patches in context; each type's share is tested against recurrence.
   `scripts/tissue_types.py`, `concepts/tissue_types_313d82d8.csv`
7. **Patient report.** A 5-page PDF made only of fixed sentences filled with numbers computed for the slide: result,
   what the model relies on, the map, the tissue composition, the 12 regions that weigh most, method, limits, and a
   review checklist and validation box left to the pathologist. `owl/report.py`

No grading or staging system is used anywhere (model, report, tissue names): see `concepts/README.md`.

## Results on the development set (508 patients, 87 recurrences)

| | C-index (5-fold cross-validation) |
|---|---|
| Mean of patch features + Cox | 0.658 ± 0.062 |
| Mean of clean patch features + Cox | 0.664 ± 0.056 |
| **Additive MIL, 20 epochs, 5 seeds (submitted model)** | **0.725 ± 0.072** |

The final setting was chosen on the same folds, so this estimate is optimistic; the hidden test set gives the
unbiased one. Risk groups stay separated when the cut-offs are chosen without each fold (log-rank p = 9.8e-11).
Removing the 10% of patches with the largest contributions changes the predicted risk 28 times more than removing
random patches. Full log: `docs/experiments.csv`.

## Repository

| Folder | Content |
|---|---|
| `owl/` | The method: tiling, artefact filter, features, MIL model, survival utilities, heat maps, report, container I/O |
| `scripts/` | One command-line step each (list below) |
| `algorithm/` | The Grand Challenge container (based on the organizers' starter kit) |
| `notebooks/` | Colab notebooks that run the scripts on the full data |
| `concepts/` | Tissue type names and the list of terms we never use |
| `splits/` | The 5 cross-validation folds |
| `docs/` | Experiment log and reviews of the code |
| `tests/` | Tests on synthetic slides (`python -m pytest tests`) |

| Script | Step |
|---|---|
| `download_leopard.py` | Labels, tissue masks and slides from the public LEOPARD bucket (AWS) |
| `make_splits.py` | Cross-validation folds balanced for recurrence |
| `extract_features.py` | Patches inside the mask → UNI2-h features, one `.h5` per case |
| `clean_patches.py` | Artefact filter: which patches are real tissue |
| `train_baseline.py` | Mean features + PCA + Cox baseline |
| `train_mil.py` | Additive MIL, cross-validation and the final model (`--final-only`) |
| `calibrate.py` | Risk → years and risk groups |
| `heatmaps.py`, `faithfulness.py`, `faithfulness_orders.py` | Heat maps and faithfulness tests on the features |
| `tissue_types.py`, `type_checks.py` | Tissue types, galleries and robustness checks |
| `prepare_model_dir.py` | The container's model folder (weights, model, calibration, tissue types, report data) |
| `make_reports.py` | Patient reports exactly as the container writes them, for review |

## Reproducing

```
pip install torch  # for your platform
pip install -r requirements.txt
python -m pytest tests
```

Then, on a GPU: `download_leopard.py` → `extract_features.py` → `clean_patches.py` → `train_mil.py` (cross-validation,
then `--final-only`) → `calibrate.py` → `tissue_types.py` → `prepare_model_dir.py`. The notebooks in `notebooks/`
show the exact arguments we used on Google Colab.

**Weights.** UNI2-h is gated: request access on Hugging Face (`MahmoodLab/UNI2-h`) with your own account and log in
(`huggingface-cli login` or `HF_TOKEN`). Its weights are never in this repository.

## Container

`algorithm/` builds the container that Grand Challenge runs (offline, one case at a time, T4 GPU: ~110 s per case).
It reads the slide and the organizers' tissue mask and writes the four outputs: predicted years, risk group,
attribution heat map (8-bit pyramidal TIFF at the mask's resolution) and the PDF report.

```
cd algorithm
./do_test_run.sh --smoke --case real-0466   # quick end-to-end check with 8 patches
./do_save.sh                                # image and model.tar.gz for Grand Challenge
```

The model folder (`algorithm/model/`, from `prepare_model_dir.py`) is not in the repository. `inference.py` can
also be called as `run(args)` with `get_args_parser()`, as the organizers' faithfulness notebook does.

## License

MIT (see `LICENSE`). The UNI2-h weights and the LEOPARD data have their own terms.
