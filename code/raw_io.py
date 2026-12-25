"""Read either instrument exports or single-header numeric CSVs."""
import csv
import math
import pandas as pd


def read_csv(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.reader(f), 1):
            if not any(value.strip() for value in row):
                continue
            if not rows and row[0].strip().upper().startswith(("START TIME", "STEP-", "TIME")):
                continue
            try:
                t, r = map(float, row[:2])
                if not (math.isfinite(t) and math.isfinite(r)):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: expected a time/resistance pair") from exc
            rows.append((t, r))
    if not rows:
        raise ValueError(f"{path}: no measurements")
    return pd.DataFrame(rows, columns=["TIME(S)", "R(OHM)"])
