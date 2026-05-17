# Project 2 — MEG brain decoding

End-to-end PyTorch pipeline for 4-class MEG classification (`rest`, `task_motor`, `task_story_math`, `task_working_memory`) for the INFOMDLR Project 2 (Utrecht University, May 2026).

Everything lives in a single Google Colab notebook: `meg_pipeline.ipynb`.

**Repo vs dataset:** Cloning or uploading the course **code** folder (e.g. `DL` from GitHub) is **not** enough. The notebook expects the separate **MEG recording dataset**: directories `Intra/` and `Cross/` full of `.h5` files from the link in `DL_project.pdf`. Without those files, training cells will fail — this is expected, not a bug in the code.

## What's in the notebook

The notebook implements all four sub-tasks (a)-(d) from the project PDF:

1. Setup (deps + Drive mount + globals).
2. Data utilities: filename parsing, HDF5 reader, anti-aliased decimation, per-channel z-score, sliding-window slicing.
3. Datasets / loaders: `MEGWindowDataset` (eager, used for Intra and for the Cross test folders) and `MEGChunkedIterable` (iterable, loads files in chunks of 8 for the Cross training pool).
4. Models: `ShallowConvNet`, `EEGNet`, `MEGTransformer`.
5. Training loop: AdamW + cosine LR schedule + gradient clipping + early stopping.
6. Intra-subject experiment (train/test on the single subject in `Intra/`).
7. Cross-subject experiment (train on 2 subjects in `Cross/train`, subject-out validation, eval on `Cross/test1`, `test2`, `test3`).
8. Hyperparameter sweep on EEGNet (window length, downsampling factor, dropout).
9. Confusion matrices and training curves.
10. Markdown answers to tasks (a)-(d), ready to be moved into the IEEE paper.

## Bundled dataset folder (local / repo)

If you keep the course files inside the repo, use this layout (already supported by the notebook):

```
project2/
  meg_pipeline.ipynb
  Final Project data/
    Intra/
      train/*.h5
      test/*.h5
    Cross/
      train/*.h5
      test1/*.h5
      test2/*.h5
      test3/*.h5
```

Run Jupyter/Colab with **working directory** = `project2/` **or** the parent folder `DL/` (the notebook searches both). If auto-discovery fails, set `MANUAL_DATA_ROOT` in the Setup cell to the folder that **directly contains** `Intra` and `Cross`.

## Getting the data

1. Download the dataset zip from the link in `DL_project (1).pdf` (password `123`).
2. Unzip it. After unzipping you should see two top-level folders, `Intra/` and `Cross/`, with `.h5` files inside.
3. Upload the unzipped folder to your Google Drive under `MyDrive/MEG_data/`, so the final layout is:

```
MyDrive/MEG_data/
  Intra/
    train/*.h5
    test/*.h5
  Cross/
    train/*.h5     (64 files, 2 subjects)
    test1/*.h5
    test2/*.h5
    test3/*.h5
```

If your data is elsewhere on Drive (for example you keep everything under `MyDrive/DL/MEG_data/`), set `MANUAL_DATA_ROOT = Path('/content/drive/MyDrive/DL/MEG_data')` in the **Setup** cell. After **Section 3**, run the **Dataset check** cell to confirm paths and list `.h5` counts.

## Running on Colab

1. Open the notebook on Colab: `File -> Upload notebook -> meg_pipeline.ipynb` (or via the GitHub tab if it is already pushed to the team repo).
2. `Runtime -> Change runtime type -> Hardware accelerator: T4 GPU`.
3. **Put the MEG dataset on Drive:** unzip the course archive (password `123` when downloading) on your computer, then upload `Intra/` and `Cross/` so you have `MyDrive/MEG_data/Intra/train/*.h5` (or the same structure inside another folder — then set `MANUAL_DATA_ROOT`).
4. Run sections **1 → 2 → 3**, then the **Dataset check** cell — you should see e.g. `[Intra] train: N .h5 files` with N > 0.
5. Run the rest (Section 6+). Training fails if `Intra/train` has no `.h5` files.
6. Expected wall-clock on a T4: roughly 5–10 min per model per regime with the defaults (3 seeds, 30 epochs, batch 32). The hyperparameter sweep is shorter (1 seed, 15 epochs per config).

## Running locally

The same notebook also works locally without Google Drive:

- Place the dataset under `./MEG_data/` next to the notebook.
- Run the notebook in JupyterLab or VS Code. The Drive-mount cell will silently fall through (`IN_COLAB = False`) and the rest of the pipeline will use the local path.

## Outputs

After `Run all` finishes, the following files are produced under `outputs/`:

- `intra_summary.csv` - mean ± std accuracy and F1 per model on Intra `train` and `test`.
- `cross_summary.csv` - mean ± std on each Cross test folder plus the average.
- `intra_vs_cross.csv` - side-by-side comparison.
- `eegnet_sweep.csv` - hyperparameter sensitivity (task c).
- `all_results.json` - full result bundle including per-seed training histories.
- `figures/eegnet_sweep.png`
- `figures/confusion_matrices.png`
- `figures/training_curves.png`

These artifacts are what the final IEEE-format paper will cite.

## Reproducibility

The notebook fixes Python / NumPy / PyTorch seeds and disables shuffling for evaluation, so re-running the same config should give the same numbers up to GPU non-determinism (cuDNN auto-tuner). Seeds 1, 2, 3 are used in the main experiments to estimate variance.
