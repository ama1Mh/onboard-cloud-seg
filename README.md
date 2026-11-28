# Onboard Cloud Segmentation on CloudSEN12

How does shrinking a cloud segmentation model to onboard size, and quantizing it to INT8,
affect each class, especially thin cloud and cloud shadow, when evaluated against human
expert labels?

**Status:** experiments for version 1 done (model-size sweep, 3 seeds); INT8 analysis and
paper writing in progress. Target: IGARSS 2027.

**Author:** Amal Mohammed Faqihi

## Setting

- **Data:** CloudSEN12 high-quality split (Aybar et al., 2022): 10,000 Sentinel-2 L1C
  patches, 509×509 px at 10 m, labelled by experts as clear, thick cloud, thin cloud or
  cloud shadow. Official split: 8,490 train / 535 val / 975 test.
- **Input:** 4 bands (B2, B3, B4, B8), reflectance = stored value / 10,000.
- **Models:** plain U-Nets with 16, 8 or 4 base channels (1.94M, 0.49M, 0.12M parameters),
  trained with the CloudSEN12 recipe (Adam 1e-3, cross-entropy, batch 32, LR ×0.1 after 4
  epochs without improvement, early stop after 10), 3 seeds each.
- **Evaluation:** CloudSEN12 protocol (per-patch PA, UA, BOA for cloud, shadow and
  valid/invalid; median BOA over patches containing the class) plus per-class IoU.
  Patches are cropped to 509×509 and no-data pixels are excluded.
- **Baselines:** the built-in masks shipped with CloudSEN12 and the pretrained UNetMobV2.
  Our evaluation reproduces the published values within 0.02 BOA.

## Main result

Shrinking the 4-band U-Net from 1.94M to 0.12M parameters lowers cloud BOA by only 0.02,
but shadow IoU falls from 91% to 74% of the 13-band UNetMobV2 reference.
See `results/summary_seeds.csv` and `figures/size_sweep.png`.

## Reproduce

All runs used Kaggle notebooks (GPU T4); see `notebooks/`.

```bash
pip install -r requirements.txt
python -m pytest -q tests                               # metric checks

python scripts/download_data.py --set test              # ~9 GB
python scripts/eval_builtin.py                          # built-in masks
python scripts/eval_pretrained.py                       # UNetMobV2 + 4-band model (GPU)

python scripts/download_data.py --set train4            # ~24 GB
python scripts/train.py --model tinyunet16 --seed 0     # also tinyunet8 / tinyunet4, seeds 0-2

python scripts/summarize_seeds.py                       # mean ± std table
python scripts/plot_size_sweep.py                       # figure
```

## Repository

| Folder | Contents |
|---|---|
| `src/` | Data loading, metrics, mask harmonization, models, pretrained-model loading |
| `scripts/` | Download, evaluation, training, summary and plotting scripts |
| `tests/` | Unit tests for the metrics |
| `results/` | CSV results (summaries and per-patch scores) |
| `logs/` | Training logs |
| `figures/` | Figures for the paper |
| `notebooks/` | Kaggle notebooks used to run the experiments |
| `paper/` | Notes and idea log |

## Data licence

CloudSEN12 is released under CC BY-NC 4.0 and is not stored in this repository.
Use `scripts/download_data.py` to fetch it.

## References

- Aybar et al. (2022). CloudSEN12, a global dataset for semantic understanding of cloud
  and cloud shadow in Sentinel-2. *Scientific Data* 9, 782.
- Cratere et al. (2025). Efficient FPGA-accelerated convolutional neural networks for
  cloud detection on CubeSats. arXiv:2504.03891.
