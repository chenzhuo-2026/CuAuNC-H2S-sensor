"""Evaluate saved models on the supplied preprocessed inputs."""
from pathlib import Path
from argparse import Namespace
from decimal import Decimal, ROUND_HALF_UP

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

import eval_unseen_h2s
from infer_mixed_gas import (CLASS_NAMES, forward_get_internals, infer_one_mixture,
                             load_fold_models)
from prepare_data import MIX, SPLIT
from train_ml_cv import extract_features

OUT = Path("runs/source_data")
R = Path("results")
LABELS = np.array(CLASS_NAMES)
ML = ("Random_Forest", "SVM_(linear)", "XGBoost")
SEEDS = (42, 7, 17, 59, 83)


def mixtures(models):
    rows, means = [], []
    source = pd.read_csv("data/sample_map.csv")
    for gas in MIX:
        x = np.load(f"data/preprocessed_mixed/X_MIX_{gas}.npy")
        mapping = source[source.group == gas].sort_values("array_index")
        dirs = [R / "mixed_gas" / f"{gas.lower()}_r{i}" for i in (1, 2, 3)]
        scores = np.concatenate([np.load(d / "softmax_ensemble.npy") for d in dirs])
        pred = np.concatenate([np.load(d / "preds.npy") for d in dirs]).ravel()
        np.testing.assert_array_equal(pred, scores.argmax(1))
        _, _, replay, labels = infer_one_mixture(models, x, "cpu")
        np.testing.assert_array_equal(pred, labels)
        np.testing.assert_allclose(scores, replay, atol=1e-4, rtol=0)
        mean = scores.mean(axis=0, dtype=np.float64)
        counts = np.bincount(pred, minlength=4)
        if scores.shape != (30, 4):
            raise ValueError(gas)
        means.append([gas, len(scores), *mean, *counts])
        print(gas, counts, "max |score difference|", abs(scores-replay).max())
        for i, row in enumerate(mapping.itertuples()):
            rows.append([gas, i, row.raw_csv, row.cycle, CLASS_NAMES[pred[i]],
                         *scores[i].astype(float), *replay[i].astype(float)])
    pd.DataFrame(means, columns=["condition", "n", *CLASS_NAMES,
                 *["count_"+c for c in CLASS_NAMES]]).to_csv(
                     OUT / "Fig_S29b_Table_S7.csv", index=False)
    pd.DataFrame(rows, columns=["condition", "index", "raw_csv", "cycle", "pred",
                 *CLASS_NAMES, *["cpu_"+c for c in CLASS_NAMES]]).to_csv(
                     OUT / "mixed_90.csv", index=False)


def embedding(model, X, y, val):
    coords = pd.read_csv(R / "tsne/tsne_coordinates.csv")
    np.testing.assert_array_equal(coords.array_index, np.arange(len(y)))
    np.testing.assert_array_equal(coords.label.str.upper(), LABELS[y])
    np.testing.assert_array_equal(np.flatnonzero(coords.split == "held-out"), val)
    features = []
    for batch in np.split(X, 5):
        _, emb = forward_get_internals(model, torch.from_numpy(batch[:, None]), True)
        features.append(emb.relu().numpy())
    saved = np.load(R / "tsne/tsne_embedding_128d.npy")
    error = abs(saved - np.concatenate(features)).max()
    print("S27 max |embedding difference|", error)
    np.testing.assert_allclose(saved, np.concatenate(features), atol=1e-3, rtol=1e-5)


@torch.no_grad()
def evaluate():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    X = np.load("data/preprocessed/X.npy")
    y = np.load("data/preprocessed/y.npy")
    feats = extract_features(X)
    predictions, folds, perclass = [], [], []

    def record(table, model, seed, fold, idx, truth, pred):
        p, r, f, _ = precision_recall_fscore_support(truth, pred, labels=range(4), zero_division=0)
        folds.append([table, model, seed, fold, np.mean(pred == truth), f.mean(), p.mean(), r.mean()])
        if table == "S3" and model == "CNN":
            for i, c in enumerate(CLASS_NAMES):
                perclass.append([fold, c, p[i], r[i], f[i]])
        for j, t, a in zip(idx, truth, pred):
            predictions.append([table, model, seed, fold, j, CLASS_NAMES[t], CLASS_NAMES[a]])

    def cv(seed):
        return enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y), 1)

    for seed in SEEDS:
        root = R / f"cnn_seed{seed}"
        models = load_fold_models(root, 500, "cpu")
        for fold, (_, ix) in cv(seed):
            pred = models[fold-1](torch.from_numpy(X[ix, None])).argmax(1).numpy()
            record("S3" if seed == 42 else "S6", "CNN", seed, fold, ix, y[ix], pred)
            hist = pd.read_csv(root / f"fold{fold}/history.csv")
            np.testing.assert_allclose(hist.val_acc.max(), np.mean(pred == y[ix]))
            if seed == 42 and fold == 1:
                embedding(models[0], X, y, ix)
        if seed == 42:
            mixtures(models)
    for name in (*ML, "KNN"):
        seed = 1 if name == "KNN" else 123
        for fold, (_, ix) in cv(seed):
            m = joblib.load(R / "ml" / f"{name}_fold{fold}.joblib")
            record("S3", name, seed, fold, ix, y[ix], m.predict(feats[ix]))

    ix = np.load(SPLIT / "test_indices.npy")
    xt = np.load(SPLIT / "X_test.npy")
    yt = np.load(SPLIT / "y_test.npy")
    test_features = extract_features(xt, augment=False)
    manifest = pd.read_csv(SPLIT / "manifest.csv").set_index("array_index")
    np.testing.assert_array_equal(manifest.loc[ix, "label"], yt)
    for fold, model in enumerate(load_fold_models(R / "cnn_concentration", 500, "cpu"), 1):
        pred = model(torch.from_numpy(xt[:, None])).argmax(1).numpy()
        record("S4", "CNN", 42, fold, ix, yt, pred)
        for name in (*ML, "KNN"):
            m = joblib.load(R / "ml_concentration/models" / f"{name}_fold{fold}.joblib")
            pred = m.predict(test_features) if name == "KNN" else m.predict_proba(test_features).argmax(1)
            record("S4", name, 1, fold, ix, yt, pred)

    keys = ["table", "model", "seed", "fold"]
    df = pd.DataFrame(predictions, columns=keys+["array_index", "true_label", "pred_label"])
    df.to_csv(OUT / "predictions.csv", index=False)
    oof = df[(df.model == "CNN") & (df.table == "S3")]
    archived = pd.read_csv(R / "cnn_seed42/oof_fig3g/fig3g_oof_predictions.csv")
    for col in ("fold", "array_index", "true_label", "pred_label"):
        np.testing.assert_array_equal(oof[col], archived[col])
    cm = confusion_matrix(oof.true_label, oof.pred_label, labels=CLASS_NAMES)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(OUT / "Fig_3g.csv")
    print("Fig 3g", cm.trace(), "/", cm.sum())
    cls = pd.DataFrame(perclass, columns=["fold", "class", "precision", "recall", "f1"])
    grouped = cls.drop(columns="fold").groupby("class", sort=False)
    grouped.mean().join(grouped.std(ddof=0).add_suffix("_sd")).to_csv(OUT / "S2.csv")
    metrics = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
    scores = pd.DataFrame(folds, columns=keys+metrics)
    scores.to_csv(OUT / "fold_metrics.csv", index=False)
    table = []
    for (t, name, seed), data in scores.groupby(keys[:3]):
        ddof = 0
        table.append([t, name, seed, "weights", ddof, *data[metrics].mean(), *data[metrics].std(ddof=ddof)])
    summary = pd.DataFrame(table, columns=keys[:3]+["source", "ddof"]+metrics+[c+"_sd" for c in metrics])
    print(summary.round(5).to_string(index=False))
    summary.to_csv(OUT / "S3_S4_S6.csv", index=False)
    means = scores[(scores.model == "CNN") & (scores.table != "S4")].groupby("seed").accuracy.mean()
    print("S6", means.mean(), means.std(ddof=0))
    means.to_csv(OUT / "S6.csv")
    s5 = OUT / "S5.csv"
    eval_unseen_h2s.main(Namespace(model_dir="results/cnn_seed42", out_csv=s5, cpu=True))
    fresh = pd.read_csv(s5)
    saved = pd.read_csv(R / "unseen_concentration/unseen_h2s_predictions.csv")
    for col in ("source_csv", "window", "pred"):
        np.testing.assert_array_equal(fresh[col], saved[col])
    s4 = df[df.table == "S4"].merge(manifest, on="array_index", validate="many_to_one")
    s4.to_csv(OUT / "S4_predictions.csv", index=False)
    s4stats = summary[summary.table == "S4"].set_index("model").loc[
        ["SVM_(linear)", "XGBoost", "Random_Forest", "KNN", "CNN"]]
    display = pd.DataFrame(index=s4stats.index)
    for key, title in zip(metrics, ["Accuracy (%)", "F1-score", "Precision", "Recall"]):
        scale, unit = (100, "0.1") if key == "accuracy" else (1, "0.01")
        def rounded(v):
            return str(Decimal(str(v * scale)).quantize(Decimal(unit), rounding=ROUND_HALF_UP))
        display[title] = s4stats[key].map(rounded) + " ± " + s4stats[key+"_sd"].map(rounded)
    display.to_csv(OUT / "S4.csv")
    print(display.to_string())
    reference = pd.read_csv(R / "source_data/predictions.csv")
    pd.testing.assert_frame_equal(df[df.table == "S4"].reset_index(drop=True),
                                  reference[reference.table == "S4"].reset_index(drop=True))
    pd.testing.assert_frame_equal(display.reset_index(), pd.read_csv(R / "source_data/S4.csv"))


if __name__ == "__main__":
    evaluate()
