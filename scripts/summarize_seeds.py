"""Average results over seeds: mean and standard deviation per model.

Reads results/trained_<model>_4b_s<seed>.csv and ..._multiclass.csv.
Writes results/summary_seeds.csv (one row per model, columns <metric>_mean and <metric>_std).
Usage:  python scripts/summarize_seeds.py
"""
import glob
import re

import pandas as pd


def load(results="results"):
    rows = []
    for f in glob.glob(f"{results}/trained_*_s[0-9]*_multiclass.csv"):
        run = re.search(r"trained_(.+)_multiclass\.csv", f).group(1)
        model, seed = re.match(r"(.+)_s(\d+)$", run).groups()
        mc = pd.read_csv(f).iloc[0].to_dict()
        paper = pd.read_csv(f.replace("_multiclass", ""))
        for _, r in paper.iterrows():
            mc[f"BOA_{r.experiment}"] = r.BOA_median
            mc[f"PAhigh_{r.experiment}"] = r.PA_high
            mc[f"UAhigh_{r.experiment}"] = r.UA_high
        mc.update(model=model, seed=int(seed))
        rows.append(mc)
    return pd.DataFrame(rows)


def main(results="results"):
    df = load(results)
    metrics = [c for c in df.columns if c.startswith(("IoU_", "F1_", "BOA_", "PAhigh_", "UAhigh_"))
               or c in ("mIoU", "macroF1")]
    g = df.groupby("model")[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out.insert(0, "n_seeds", df.groupby("model").size())
    out = out.round(4)
    out.to_csv(f"{results}/summary_seeds.csv")
    cols = ["n_seeds"] + [f"{m}_{s}" for m in ["BOA_a_cloud", "BOA_b_shadow", "IoU_thin", "IoU_shadow", "mIoU"]
                          for s in ("mean", "std")]
    print(out[cols].to_string())


if __name__ == "__main__":
    main()
