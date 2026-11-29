"""INT8 experiment: quantize every trained TinyUNet and compare FP32 vs INT8 on the test split.

Runs on the CPU (no GPU needed). Needs the trained checkpoints (*.pt) and the
val + test splits (4 bands + labels):
    python scripts/download_data.py --set eval4
    python scripts/eval_int8.py --ckpt-dir /kaggle/input/onboard-cloud-seg-checkpoints

Quick test (8 test patches, one model):
    python scripts/eval_int8.py --ckpt-dir ... --models tinyunet4 --seeds 0 --limit 8

Writes:
    results/int8.csv              paper-format scores (BOA, PA, UA, IoU) per run x precision x task
    results/int8_multiclass.csv   4-class IoU / F1 per run x precision
    results/int8_latency.csv      CPU latency (1 thread and all threads) and file size
    results/int8_summary.csv      mean +- std over seeds, and the INT8 - FP32 change
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data import load, crop, valid_mask, N_PATCHES                      # noqa: E402
from src.int8 import (CalibrationReader, export_onnx, quantize, session,     # noqa: E402
                      predict_all, latency_ms, size_mb)
from src.metrics import EXPERIMENTS, evaluate, multiclass_confusion, multiclass_scores  # noqa

BANDS = ["B2", "B3", "B4", "B8"]


def find_ckpt(ckpt_dir, run):
    hits = glob.glob(os.path.join(ckpt_dir, "**", f"{run}.pt"), recursive=True)
    return hits[0] if hits else None


def score(preds, gts, valids, run, precision):
    rows = []
    for exp, pos in EXPERIMENTS.items():
        _, s = evaluate(preds, gts, valids, pos, pos)
        s.update(run=run, precision=precision, experiment=exp)
        rows.append(s)
    cm = sum(multiclass_confusion(p, g, v) for p, g, v in zip(preds, gts, valids))
    mc = multiclass_scores(cm)
    mc.update(run=run, precision=precision)
    return rows, mc


def summarise(mc_df):
    """Mean +- std over seeds per model and precision, plus the per-seed INT8 - FP32 change."""
    mc_df = mc_df.copy()
    mc_df["model"] = mc_df.run.str.replace(r"_s\d+$", "", regex=True)
    cols = [c for c in mc_df.columns if c.startswith("IoU_") or c == "mIoU"]
    g = mc_df.groupby(["model", "precision"])[cols]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).reset_index()
    wide = mc_df.pivot_table(index=["model", "run"], columns="precision", values=cols)
    delta = pd.DataFrame({c: wide[(c, "int8")] - wide[(c, "fp32")] for c in cols})
    dg = delta.groupby("model")
    d = dg.mean().add_suffix("_mean").join(dg.std(ddof=1).add_suffix("_std")).reset_index()
    d.insert(1, "precision", "int8_minus_fp32")
    return pd.concat([summary, d], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--root", default="/tmp/cloudsen12")
    ap.add_argument("--models", nargs="+", default=["tinyunet4", "tinyunet8", "tinyunet16"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--calib", type=int, default=64, help="validation patches for calibration")
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"],
                    help="how activation ranges are chosen during calibration")
    ap.add_argument("--keep-io-fp32", action="store_true",
                    help="keep the first and last layers in FP32")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _percentile_io")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test patches")
    ap.add_argument("--onnx-dir", default="onnx")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    import torch
    from src.models import build_model

    n = args.limit or N_PATCHES["test"]
    gt = load(args.root, "test", "LABEL_manual_hq", "uint8")
    arrays = [load(args.root, "test", f"L1C_{b}", "int16") for b in BANDS]
    gts = [np.asarray(crop(gt[i])) for i in range(n)]
    valids = [valid_mask(np.asarray(crop(arrays[0][i]))) for i in range(n)]
    os.makedirs(args.onnx_dir, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    rows, mc_rows, lat_rows = [], [], []
    for model_name in args.models:
        for seed in args.seeds:
            run = f"{model_name}_4b_s{seed}"
            ckpt = find_ckpt(args.ckpt_dir, run)
            if ckpt is None:
                print(f"== {run}: checkpoint not found, skipped")
                continue
            print(f"== {run}")
            model = build_model(model_name, len(BANDS))
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            fp32 = export_onnx(model, len(BANDS), os.path.join(args.onnx_dir, f"{run}_fp32.onnx"))
            int8 = quantize(fp32, os.path.join(args.onnx_dir, f"{run}_int8{args.tag}.onnx"),
                            CalibrationReader(args.root, BANDS, n=args.calib),
                            method=args.method, keep_io_fp32=args.keep_io_fp32)

            for precision, path in [("fp32", fp32), ("int8", int8)]:
                preds = predict_all(session(path), arrays, n)
                r, mc = score(preds, gts, valids, run, precision)
                rows += r
                mc_rows.append(mc)
                print(f"  {precision}: cloud BOA {r[0]['BOA_median']:.3f}  mIoU {mc['mIoU']:.3f} | "
                      f"IoU clear {mc['IoU_clear']:.3f}, thick {mc['IoU_thick']:.3f}, "
                      f"thin {mc['IoU_thin']:.3f}, shadow {mc['IoU_shadow']:.3f}")
                lat_rows.append(dict(run=run, precision=precision, size_MB=size_mb(path),
                                     latency_ms_1thread=latency_ms(path, len(BANDS), 1),
                                     latency_ms_all_threads=latency_ms(path, len(BANDS), None),
                                     cpu_threads=os.cpu_count()))
                print("  {precision}: {size_MB:.2f} MB, {latency_ms_1thread:.0f} ms (1 thread), "
                      "{latency_ms_all_threads:.0f} ms (all threads)".format(**lat_rows[-1]))

    first = ["run", "precision", "experiment", "BOA_median"]
    df = pd.DataFrame(rows)
    df[first + [c for c in df.columns if c not in first]].round(4).to_csv(
        os.path.join(args.out, f"int8{args.tag}.csv"), index=False)
    mc_df = pd.DataFrame(mc_rows)
    mc_df.round(4).to_csv(os.path.join(args.out, f"int8_multiclass{args.tag}.csv"), index=False)
    pd.DataFrame(lat_rows).round(2).to_csv(os.path.join(args.out, f"int8_latency{args.tag}.csv"), index=False)
    summary = summarise(mc_df)
    summary.round(4).to_csv(os.path.join(args.out, f"int8_summary{args.tag}.csv"), index=False)
    print("\nINT8 - FP32 change (mean over seeds):")
    show = ["model"] + [f"IoU_{k}_mean" for k in ["clear", "thick", "thin", "shadow"]] + ["mIoU_mean"]
    print(summary[summary.precision == "int8_minus_fp32"][show].round(4).to_string(index=False))
    print(f"\nsettings: method={args.method}, calib={args.calib}, keep_io_fp32={args.keep_io_fp32}")
    print(f"Saved results to {args.out}/ (tag '{args.tag}')")


if __name__ == "__main__":
    main()
