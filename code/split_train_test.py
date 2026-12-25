"""Build the S4 concentration split from the recording manifest."""
import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT = Path("data/concentration_split")
GROUPS = ("H2S", "CH4", "CO2", "AIR")


def split_s4(blocks, source, out, seed=42):
    """Use a frozen recording order, never filesystem or array adjacency."""
    files = (pd.read_csv(SPLIT / "manifest.csv", usecols=["array_index", "group", "raw_csv"])
             .sort_values("array_index").drop_duplicates(["group", "raw_csv"]))
    if files.raw_csv.duplicated().any() or len(files) != 32:
        raise ValueError("Expected 32 distinct S4 sources")
    rng = random.Random(seed)
    rows, signals, train, test = [], [], [], []
    for label, group in enumerate(GROUPS):
        meta = source[source.group == group]
        paths = files.loc[files.group == group, "raw_csv"].tolist()
        if set(paths) != set(meta.raw_csv) or len(paths) != (2 if label == 3 else 10):
            raise ValueError(f"Invalid sources for {group}")
        levels = {}
        for path in paths:
            level = Path(path).stem.split("_")[-1] if label != 3 else "air"
            cycles = meta[meta.raw_csv == path].sort_values("cycle")
            np.testing.assert_array_equal(cycles.cycle, np.arange(1, 11))
            for r in cycles.itertuples():
                levels.setdefault(level, []).append(len(rows))
                signals.append(blocks[group][r.array_index - meta.array_index.min()])
                rows.append((label, group, level, path, r.cycle))
        if label == 3:
            tr, te = train_test_split(levels["air"], test_size=4, random_state=seed)
            train.extend(tr)
            test.extend(te)
        else:
            if len(levels) != 10:
                raise ValueError(f"Expected ten distinct levels for {group}")
            held = rng.sample(list(levels), 2)
            train.extend(i for k in levels if k not in held for i in levels[k])
            test.extend(i for k in held for i in levels[k])
            print(group, "held out:", held)
    np.testing.assert_array_equal(sorted(train + test), np.arange(320))
    frame = pd.DataFrame(rows, columns=["label", "group", "level", "raw_csv", "cycle"])
    frame.index.name = "array_index"
    frame["partition"] = "train"
    frame.loc[test, "partition"] = "test"
    frame["within_partition"] = -1
    X, y = np.stack(signals), frame.label.to_numpy()
    np.testing.assert_array_equal(np.bincount(y[test]), [20, 20, 20, 4])
    if set(map(bytes, X[train])).intersection(map(bytes, X[test])):
        raise ValueError("Duplicate waveform across S4 partitions")
    counts = frame.groupby(["group", "raw_csv", "partition"]).size().unstack(fill_value=0)
    if ((counts.train > 0) & (counts.test > 0) & (counts.index.get_level_values(0) != "AIR")).any():
        raise ValueError("Target recording present in both S4 partitions")
    out.mkdir(parents=True, exist_ok=True)
    for part, idx in (("train", train), ("test", test)):
        frame.loc[idx, "within_partition"] = np.arange(len(idx))
        for name, values in [(f"{part}_indices", idx), (f"X_{part}", X[idx]), (f"y_{part}", y[idx])]:
            np.save(out / name, values)
    frame.to_csv(out / "manifest.csv")
    counts.to_csv(out / "s4_source_overlap.csv")


if __name__ == "__main__":
    from prepare_data import main
    main()
