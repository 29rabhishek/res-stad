# Joint-training data preparation (`preprocessing/`)

One preprocessing, applied identically to every dataset, written straight to the `.pt` tree that
[`res_stad/train_joint.py`](../res_stad/train_joint.py) reads. No `.npz` step.

```
preprocessing/
├── common/
│   ├── prc1_core.py       # the pipeline (filter, notch, resample, repair, CAR, normalise, window) + invert()
│   ├── run_dataset.py     # shared CLI / parallel driver / splits / manifest for every dataset script
│   ├── pt_writer.py       # .pt writer, per-dataset manifests, merged manifest.json + contract checks
│   ├── splits.py          # subject-level split JSON (committed in splits/)
│   ├── channel_positions.py   # channel name -> standard_1005 xyz (the single source of truth)
│   └── mne_io.py          # any MNE-readable file -> (C, T) microvolts
├── datasets/              # one thin script per dataset: where the recordings are, how to read one
│   ├── physionet_to_pt.py  deap_to_pt.py  things_eeg2_to_pt.py  seed4_to_pt.py   (train / val)
│   └── srm_to_pt.py                                                              (held-out TEST dataset)
├── splits/                # committed subject splits, one JSON per dataset
├── run_all.sh             # converts every dataset, then runs verify_pt_tree.py (OUT=... WORKERS=48 bash preprocessing/run_all.sh)
├── verify_pt_tree.py      # contract + per-dataset signal checks on a finished tree
├── tests/test_prc1_core.py
└── seed4/ deap/ localizemi/   # the original per-dataset PrC-1 scripts (single-dataset runs, kept as they were)
```

## The preprocessing (same for all datasets)

| Step | Setting |
|---|---|
| band-pass | 0.5 - 75 Hz, zero phase (4th-order IIR high-pass, FIR low-pass). 75 Hz is below the native Nyquist of every dataset (lowest: PhysioNet, 80 Hz), so none gets a spectral fingerprint |
| notch | 50 Hz for DEAP, SEED-IV, THINGS-EEG2, SRM; 60 Hz for PhysioNet (a 60 Hz line is visible, no 50 Hz). Both lie inside the band; harmonics (100/120 Hz) are above it |
| resample | 256 Hz, after the low-pass (PhysioNet 160 Hz and SEED-IV 200 Hz are upsampled; their content ends below 75 Hz anyway) |
| bad channels | flatline / variance outlier / uncorrelated per 60 s block; repaired by spherical spline with a fixed head-sphere origin; recorded in `bad_mask` |
| reference | common average over all channels, after repair |
| normalise | one (median, 1.4826 MAD) per recording over all channels and samples; soft clip `5 tanh(x/5)` |
| windows | 4 s = 1024 samples, non-overlapping, partial tail dropped. Train with `--patch 32` (125 ms tokens, 32 per window) |

Only the notch differs between datasets. `common_hash` in every manifest row hashes everything else;
`merge_manifests()` refuses to merge datasets whose hashes differ.

## Run

Environment with mne, torch, scipy, scikit-learn: `/storage/ab_abhishek/conda/envs/srgdiff`.

```bash
OUT=/path/to/pt_root
python preprocessing/datasets/physionet_to_pt.py   --out $OUT --workers 32
python preprocessing/datasets/deap_to_pt.py        --out $OUT --workers 32
python preprocessing/datasets/things_eeg2_to_pt.py --out $OUT --workers 32
python preprocessing/datasets/seed4_to_pt.py       --out $OUT --workers 16
python preprocessing/datasets/srm_to_pt.py         --out $OUT --workers 32     # held-out test dataset
python preprocessing/verify_pt_tree.py --root $OUT
```

`OUT=$OUT WORKERS=48 bash preprocessing/run_all.sh` does all of the above in order (re-running skips existing recordings; `OVERWRITE=1` redoes them).
`--limit N` converts only the first N recordings (smoke test); `--overwrite` redoes existing files.
Splits come from `splits/<dataset>.json` (written on first run from a seeded subject-level draw,
then reused). SRM puts every subject in `test`, so it cannot reach training or validation.

## Data notes (read before re-running)

- **THINGS-EEG2 (`nm000232`) is a git-annex repo.** The `.bdf` files are symlinks, and the content is only present after
  `cd .../nm000232 && git annex get -J8 sub-*/ses-*/eeg/*_eeg.bdf` (about 30 GB from the `nemar-s3` remote). Before that, 134 of
  the 319 recordings were dangling links. The driver skips any recording whose file does not exist, logs which subjects have no
  usable file, and draws the split only over subjects that do, so a partial download cannot produce an empty validation set silently.
  If subjects are added later, delete `splits/things_eeg2.json` (or add them to it) and re-run.
- **SRM `sub-041`** has an invalid EDF start time (`10.55.60`, seconds = 60). `mne_io.read_eeg` repairs this automatically (it reads a copy with
  the timestamp clamped; the signal is untouched). No other file in any dataset needed it.
- **Converted tree used for training:** `/bhallukah/s24013/Datasets_ihub_project/joint_pt_256hz` (45 GB, 2,075 files, 198,002 windows,
  256 Hz, `T = 1024`; `verify_pt_tree.py` reports `contract OK`).

| Dataset | Train | Val | Test |
|---|---|---|---|
| DEAP | 27,324 windows / 29 subj | 2,620 / 3 | - |
| PhysioNet | 38,501 / 98 | 4,328 / 11 | - |
| SEED-IV | 32,565 / 13 | 5,010 / 2 | - |
| THINGS-EEG2 | 70,145 / 9 | 8,329 / 1 (`sub-08`) | - |
| SRM | - | - | 9,180 / all 111 |

## One `.pt` file = one recording

`data (n,C,T) float32`, `channel_positions (C,3)` metres, `bad_mask (n,C) bool`,
`norm_stats (n,2)` [mu, sigma] in microvolts, `segment_id (n,)`, `window_start (n,)`,
`extra` (e.g. SEED-IV emotion `label`), `metadata`. `prc1_core.invert(data, norm_stats, cfg)`
returns microvolts in the PrC domain (repaired, average-referenced).

## Then train

```bash
python res_stad/train_joint.py mae  --pt_root $OUT --out runs/joint/mae  --epochs 100 --batch_size 32 --lr 2e-4 --resume
python res_stad/train_joint.py stad --pt_root $OUT --mae runs/joint/mae/best.pt --out runs/joint/stad --epochs 50 --ratios 4 8 --resume
python res_stad/train_joint.py eval --pt_root $OUT --ckpt runs/joint/stad/best.pt --split test --datasets srm --ratios 4 8
```
See [res_stad/README.md](../res_stad/README.md) for batch size, logging, validation and resume.

## Known limits

- DEAP emotion labels are not attached (needs the BDF Status-channel trial events).
- Average reference includes the channels that super-resolution later hides, so the observed
  channels carry one linear constraint on the missing ones. SRM is average-referenced by its authors,
  so the property exists on the test set regardless.
- Roughly 0.5 - 3% of samples exceed 5 MAD-sigma before the soft clip (heavier tails in DEAP).
- The MFE loss is quadratic in window length: at 256 Hz (1024 samples) it costs about 4x what it did at 128 Hz.
