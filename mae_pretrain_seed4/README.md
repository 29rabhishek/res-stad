# Masked Autoencoder (MAE) Pretraining Suite (`mae_pretrain_seed4/`)

> This is the **fixed-montage SEED-IV** MAE (31 channels, 8-sample patches) that `res_stad/train_fixed_montage.py` loads.
> For cross-dataset training the MAE is trained by `python res_stad/train_joint.py mae ...` (position-based, any montage; see `res_stad/README.md`).

This directory contains the Vision Transformer (ViT) Masked Autoencoder backbone pretraining scripts for learning spatio-temporal EEG representations.

---

## 📁 File Manifest & Descriptions

| File | Description |
| :--- | :--- |
| **`train_mae_31ch_kfold.py`** | 5-Fold cross-validation MAE pretraining script for 31-channel high-resolution EEG. |
| **`mae_for_eeg.py`** | ViT Patch-based Masked Autoencoder neural network architecture. Slices continuous 4-second EEG into 100 temporal patches of length 8. |
| **`config_seed4.py`** | Hyperparameter configurations for MAE pretraining (patch size, embedding dimension, heads, depth). |
| **`dataset_seed4_kfold.py`** | K-Fold dataset loader for SEED-IV preprocessed arrays. |
| **`validate_mae.py`** | Evaluates MAE reconstruction fidelity and masked patch prediction accuracy. |

---

## 🚀 How to Pretrain MAE

```bash
python3 mae_pretrain_seed4/train_mae_31ch_kfold.py \
  --data_path /DATA/EEG-MTP/seed4/eeg_processed_data \
  --epochs 200 \
  --batch_size 64 \
  --fold 0 \
  --output_dir outputs/mae
```
