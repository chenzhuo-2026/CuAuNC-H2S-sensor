"""CNN ensemble inference on a single raw CSV recording.

Reuses the training preprocessing: K-means anomaly removal -> per-window
Min-Max normalization -> air-baseline linear detrending -> interpolation to
500 points -> Gaussian smoothing (sigma=1.0). Models are the frozen seed-42
five-fold CNN (results/cnn_seed42/fold{1-5}/best_model.pth).

"""
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from data_process import parse_preprocessing_args, align_time, remove_anomaly_10s_window, split_and_normalize
from raw_io import read_csv
from model import CNN1D

CLASS_NAMES = ["H2S", "CH4", "CO2", "AIR"]


def recording_inputs(df, clusters, edge, all_air):
    """Single-record inference uses the anomaly mask without the extra z-score filter."""
    clean = remove_anomaly_10s_window(df, None, clusters, edge, z_filter=False)
    periods = split_and_normalize(clean, all_air=all_air)
    return np.asarray([align_time(p)["R(OHM)_detrended"].to_numpy() for p in periods],
                      dtype=np.float32).reshape(-1, 500)


def load_fold_models(model_dir, device):
    models = []
    for k in range(1, 6):
        m = CNN1D(input_length=500, num_classes=4).to(device)
        ckpt = torch.load(os.path.join(model_dir, f"fold{k}", "best_model.pth"),
                          map_location=device)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def infer(models, X_np, device):
    X = torch.tensor(X_np, dtype=torch.float32, device=device).unsqueeze(1)  # (N,1,500)
    all_probs = []
    for m in models:
        logits = m(X)
        all_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    ens = np.stack(all_probs, axis=0).mean(axis=0)  # (N,4)
    preds = ens.argmax(axis=1)
    return ens, preds


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"n_clusters={args.n_clusters}  edge_sec={args.edge_sec}  all_air={args.all_air}")

    df = read_csv(args.csv)
    print(f"raw points: {len(df)}, t_max={df['TIME(S)'].max():.1f}s")
    X = recording_inputs(df, args.n_clusters, args.edge_sec, args.all_air)
    print(f"valid 20s windows: {len(X)}")
    if not len(X):
        print("no valid windows")
        return
    print(f"X shape: {X.shape}")

    models = load_fold_models(args.model_dir, device)
    ens, preds = infer(models, X, device)

    print("\n===== per-window prediction =====")
    for i in range(len(preds)):
        p = CLASS_NAMES[preds[i]]
        s = "  ".join(f"{c}={ens[i,j]:.3f}" for j, c in enumerate(CLASS_NAMES))
        print(f"  win{i+1:02d}: pred={p:<4}  {s}")

    print("\n===== summary =====")
    dist = {c: int((preds == k).sum()) for k, c in enumerate(CLASS_NAMES)}
    print(f"prediction distribution: {dist}")
    print(f"per-class mean ensemble softmax: " +
          "  ".join(f"{c}={ens[:,k].mean():.3f}" for k, c in enumerate(CLASS_NAMES)))
    if args.gas in dist:
        n = len(preds)
        hit = dist[args.gas]
        print(f"correct as {args.gas}: {hit}/{n} ({hit/n*100:.1f}%)")

    if args.output_csv:
        os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
        out = pd.DataFrame(ens, columns=[f"p_{c}" for c in CLASS_NAMES])
        out.insert(0, "pred", [CLASS_NAMES[p] for p in preds])
        out.insert(0, "window", np.arange(1, len(preds)+1))
        out.to_csv(args.output_csv, index=False)
        print(f"\nper-window CSV -> {args.output_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--gas", choices=[*CLASS_NAMES, "MIX"], help="Optional reference label for scoring")
    p.add_argument("--model_dir", default="results/cnn_seed42")
    p.add_argument("--output_csv", default=None)
    args = parse_preprocessing_args(p)
    main(args)
