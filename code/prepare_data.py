"""Prepare input arrays from raw CSVs in sample map order."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data_process import preprocess_data
from raw_io import read_csv
from split_train_test import SPLIT, split_s4

MIX = ("H2S_CH4", "H2S_CO2", "H2S_CH4_CO2")
GASES = ("H2S", "CH4", "CO2", "AIR")

UNSEEN = ("20ppb", "50ppb", "50ppm", "100ppm", "150ppm")


def unseen_inputs(n_clusters, edge_sec, all_air):
    from infer_unseen_h2s import recording_inputs

    paths = [Path("data/raw_data/unseen_H2S") / f"{c}.csv" for c in UNSEEN]
    return {
        "X": np.stack([recording_inputs(read_csv(p), n_clusters, edge_sec, all_air) for p in paths]),
        "source_path": np.array([p.as_posix() for p in paths]),
        "source_sha256": np.array([hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]),
    }


def prepare_data(out, *, h2s, ch4, co2, air, mix, s4_h2s_edge, seed=42):
    settings = dict(zip(GASES, (h2s, ch4, co2, air)))
    source = pd.read_csv("data/sample_map.csv")
    blocks = {}
    with TemporaryDirectory() as tmp:
        for group, frame in source.groupby("group"):
            clusters, edge, all_air = mix if group in MIX else settings[group]
            windows = {}
            for file in frame.raw_csv.unique():
                df = read_csv(file)
                # Exercise the same reader on a one-header copy, including point 1.
                single = Path(tmp) / "single.csv"
                df.to_csv(single, index=False)
                pd.testing.assert_frame_equal(read_csv(single), df, check_exact=True)
                periods = preprocess_data([df], [file], clusters, edge, all_air=all_air)
                for cycle, p in enumerate(periods, 1):
                    windows[file, cycle] = p["R(OHM)_detrended"].to_numpy()
            ordered = frame.sort_values("array_index")
            blocks[group] = np.stack([windows.pop((r.raw_csv, r.cycle))
                                      for r in ordered.itertuples()]).astype("float32")
            if windows:
                raise ValueError(f"Unmapped cycles: {list(windows)}")

    def save(name, value, ref=None):
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if ref is not None:
            np.testing.assert_array_equal(value, np.load(ref))
        np.save(target, value)

    X = np.concatenate([blocks[g] for g in GASES])
    y = np.repeat(np.arange(4), [len(blocks[g]) for g in GASES])
    save("preprocessed/X.npy", X, "data/preprocessed/X.npy")
    save("preprocessed/y.npy", y, "data/preprocessed/y.npy")
    unseen = unseen_inputs(*h2s)
    with np.load("data/preprocessed/unseen_h2s.npz") as saved:
        for key, value in unseen.items():
            np.testing.assert_array_equal(value, saved[key])
    np.savez(out / "preprocessed/unseen_h2s.npz", **unseen)
    for group in MIX:
        name = f"preprocessed_mixed/X_MIX_{group}.npy"
        save(name, blocks[group], Path("data") / name)
    target = out / ("s4" if seed == 42 else f"s4_seed{seed}")
    h2s_rows = source[source.group == "H2S"].sort_values("array_index")
    clusters, _, all_air = h2s
    s4_h2s = np.empty_like(blocks["H2S"])
    for file, rows in h2s_rows.groupby("raw_csv"):
        periods = preprocess_data([read_csv(file)], [file], clusters, s4_h2s_edge,
                                  all_air=all_air, drop_filtered=True)
        for r in rows.itertuples():
            s4_h2s[r.array_index] = periods[r.cycle-1]["R(OHM)_detrended"].to_numpy()
    assert np.isfinite(s4_h2s).all()
    split_s4(dict(blocks, H2S=s4_h2s), source, target, seed)
    if seed == 42:
        for part in ("train", "test"):
            for key in (f"X_{part}", f"y_{part}", f"{part}_indices"):
                np.testing.assert_array_equal(np.load(target / f"{key}.npy"),
                                              np.load(SPLIT / f"{key}.npy"))
        pd.testing.assert_frame_equal(pd.read_csv(target / "manifest.csv"),
                                      pd.read_csv(SPLIT / "manifest.csv"))
        print("Matched 320 CV, 50 unseen, 90 mixture and 256+64 S4 inputs and indices.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for gas in (*GASES, "MIX"):
        parser.add_argument("--" + gas.lower(), required=True, nargs=3,
                            metavar=("CLUSTERS", "SECONDS", "SKIP_DETREND"))
    parser.add_argument("--s4-h2s-edge", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/data"))
    args = vars(parser.parse_args())
    for gas in (*GASES, "MIX"):
        key = gas.lower()
        count, edge, skip = args[key]
        try:
            count, edge = int(count), float(edge)
        except ValueError:
            parser.error(f"Invalid numeric settings for {gas}")
        if count < 1 or not np.isfinite(edge) or edge < 0 or skip not in ("0", "1"):
            parser.error(f"Invalid preprocessing settings for {gas}")
        args[key] = (count, edge, skip == "1")
    if not np.isfinite(args["s4_h2s_edge"]) or args["s4_h2s_edge"] < 0:
        parser.error("Invalid S4 half-window")
    prepare_data(**args)


if __name__ == "__main__":
    main()
