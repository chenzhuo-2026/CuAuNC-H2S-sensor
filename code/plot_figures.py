"""Plot results from evaluate.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from raw_io import read_csv
from prepare_data import MIX, GASES
from eval_unseen_h2s import CANONICAL

OUT = Path("runs/figures")
SRC = Path("runs/source_data")


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def matrix(name, a, labels, cmap, fmt, vmax):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = ax.imshow(a, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(4), GASES)
    ax.set_yticks(range(len(labels)), labels)
    for (i, j), value in np.ndenumerate(a):
        ax.text(j, i, format(value, fmt), ha="center", va="center",
                color="white" if value > .6*vmax else "black")
    fig.colorbar(im, ax=ax)
    save(fig, name)


def traces(name, files):
    fig, axes = plt.subplots(len(files), 1, sharex=True, figsize=(9, len(files)),
                             gridspec_kw={"hspace": 0})
    for ax, (label, path) in zip(axes, files):
        df = read_csv(path)
        ax.plot(df["TIME(S)"], df["R(OHM)"]/1e6, color="darkorange", lw=.65)
        for start in range(10, 200, 20):
            ax.axvspan(start, start+10, color="orange", alpha=.16)
        ax.text(.99, .95, label, transform=ax.transAxes, ha="right", va="top")
        ax.margins(x=0, y=.25)
    axes[-1].set_xlabel("Time (s)")
    fig.supylabel("Resistance (MΩ)")
    save(fig, name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hist = pd.read_csv("results/cnn_seed42/fold1/history.csv")
    fig, left = plt.subplots(figsize=(7, 4))
    right = left.twinx()
    for key, style in [("train", "-"), ("val", "--")]:
        left.plot(hist.epoch, hist[key+"_loss"], style, color="crimson", label=key+" loss")
        right.plot(hist.epoch, hist[key+"_acc"], style, color="steelblue", label=key+" accuracy")
    left.set(xlabel="Epoch", ylabel="Loss", ylim=(0, 2))
    right.set(ylabel="Accuracy", ylim=(0, 1))
    fig.legend(loc="center right", bbox_to_anchor=(.89, .53))
    save(fig, "Fig_3f")
    matrix("Fig_3g", pd.read_csv(SRC / "Fig_3g.csv", index_col=0).values, GASES, "Blues", "d", 120)
    points = pd.read_csv("results/tsne/tsne_coordinates.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    for split, marker in [("train", "o"), ("held-out", "^")]:
        for gas, color in zip(GASES, ["tab:orange", "tab:blue", "tab:red", "gray"]):
            p = points[(points.label == gas) & (points.split == split)]
            ax.scatter(p.tsne_1, p.tsne_2, s=18 if marker=="o" else 32, marker=marker,
                       color=color, alpha=.55 if marker=="o" else 1, label=gas+" "+split)
    ax.set(xlabel="t-SNE component 1", ylabel="t-SNE component 2")
    ax.legend(ncol=2)
    save(fig, "Fig_S27")
    traces("Fig_S28", [(c, Path("data/raw_data")/f) for c, f in CANONICAL])
    traces("Fig_S29a", [(g.replace("_", "+")+f" r{i}", f"data/raw_mixed/{g.lower()}_r{i}.csv")
                         for g in MIX for i in (3, 2, 1)])
    scores = pd.read_csv(SRC / "Fig_S29b_Table_S7.csv")
    matrix("Fig_S29b", scores[list(GASES)].values, scores.condition, "YlOrRd", ".3g", 1)


if __name__ == "__main__":
    main()
