"""Evaluate the five saved CNNs on preprocessed unseen H2S concentrations."""
import argparse
import os

import numpy as np
import pandas as pd
import torch

import infer_unseen_h2s as isc
from prepare_data import UNSEEN

CANONICAL = [(c, f"unseen_H2S/{c}.csv") for c in UNSEEN]
CLASS_NAMES = isc.CLASS_NAMES


def main(args):
    device = torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
    models = isc.load_fold_models(args.model_dir, device)
    with np.load("data/preprocessed/unseen_h2s.npz") as inputs:
        waves = inputs["X"]
        paths = inputs["source_path"]
        hashes = inputs["source_sha256"]
    assert waves.shape == (len(UNSEEN), 10, 500)
    rows = []
    for i, conc in enumerate(UNSEEN):
        path, s, X = paths[i], hashes[i], waves[i]
        assert os.path.basename(path) == f"{conc}.csv"
        ens, preds = isc.infer(models, X, device)
        h2s = int((preds == 0).sum())
        for w in range(len(preds)):
            rows.append({
                "concentration": conc, "source_csv": os.path.basename(path),
                "source_path": path, "source_sha256": s, "window": w + 1,
                "pred": CLASS_NAMES[preds[w]],
                "p_H2S": round(float(ens[w, 0]), 4),
                "p_CH4": round(float(ens[w, 1]), 4),
                "p_CO2": round(float(ens[w, 2]), 4),
                "p_AIR": round(float(ens[w, 3]), 4),
                "correct_H2S": int(preds[w] == 0)})
        print(f"  {conc:<7} {os.path.basename(path):<14} sha256={s[:12]}...  {h2s}/10 H2S")

    df_out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df_out.to_csv(args.out_csv, index=False)

    # traceability assertions
    total = len(df_out)
    total_h2s = int(df_out["correct_H2S"].sum())
    assert total == 50
    assert all(df_out.groupby("concentration").size() == 10)
    assert len(df_out["source_sha256"].unique()) == 5
    for _, r in df_out.iterrows():
        ps = [r["p_H2S"], r["p_CH4"], r["p_CO2"], r["p_AIR"]]
        assert CLASS_NAMES[ps.index(max(ps))] == r["pred"]
    print(f"\n-> {args.out_csv} ({total} rows); per-conc: "
          f"{df_out.groupby('concentration')['correct_H2S'].sum().to_dict()}")
    print(f"TOTAL: {total_h2s}/50 H2S")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--model_dir", type=str,
                   default="results/cnn_seed42")
    p.add_argument("--out_csv", type=str,
                   default="runs/unseen_h2s_predictions.csv")
    args = p.parse_args()
    main(args)
