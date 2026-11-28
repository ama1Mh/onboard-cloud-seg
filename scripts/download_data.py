"""Download the parts of CloudSEN12 (high-quality split) used in this project.

Data: Aybar et al. (2022), Hugging Face csaybar/CloudSEN12-high, licence CC BY-NC 4.0.
The data is NOT stored in this repository.

Usage:
    python scripts/download_data.py --set test     # test split: 13 bands, labels, built-in masks (~9 GB)
    python scripts/download_data.py --set train4   # train/val/test: 4 bands + labels (~24 GB)
    python scripts/download_data.py --set eval4    # val/test: 4 bands + labels (~3.5 GB, for INT8)
"""
import argparse

from huggingface_hub import snapshot_download

REPO = "csaybar/CloudSEN12-high"
ALL13 = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
BANDS4 = ["B2", "B3", "B4", "B8"]
BUILTIN = ["s2cloudless", "fmask", "sen2cor", "qa60", "kappamask_L1C", "kappamask_L2A",
           "cd_fcnn_rgbi", "cd_fcnn_rgbi_swir"]

SETS = {
    "test": ([f"test/L1C_{b}.dat" for b in ALL13] +
             ["test/LABEL_manual_hq.dat", "test/metadata.csv"] +
             [f"test/LABEL_{m}.dat" for m in BUILTIN]),
    "train4": ([f"{s}/L1C_{b}.dat" for s in ["train", "val", "test"] for b in BANDS4] +
               [f"{s}/LABEL_manual_hq.dat" for s in ["train", "val", "test"]] +
               [f"{s}/metadata.csv" for s in ["train", "val", "test"]]),
    "eval4": ([f"{s}/L1C_{b}.dat" for s in ["val", "test"] for b in BANDS4] +
              [f"{s}/LABEL_manual_hq.dat" for s in ["val", "test"]]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--root", default="/tmp/cloudsen12")
    args = ap.parse_args()
    path = snapshot_download(REPO, repo_type="dataset", allow_patterns=SETS[args.set],
                             local_dir=args.root)
    print(f"downloaded '{args.set}' to {path}")


if __name__ == "__main__":
    main()
