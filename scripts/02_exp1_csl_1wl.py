import os
import sys
import csv
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets import build_csl_dataset, GraphSample
from src.models import GINClassifier, NodeMLPClassifier, count_parameters, train_eval_fold


def prepare_node_arrays(
    samples: list[GraphSample],
    indices: np.ndarray,
    mode: str,
    scaler: StandardScaler | None = None,
    fit_scaler: bool = False,
):
    raw_extra = []
    for idx in indices:
        g = samples[idx]
        if mode == "raw":
            raw_extra.append(np.empty((g.adj.shape[0], 0)))
        elif mode == "tri":
            raw_extra.append(g.tri)
        elif mode == "lappe":
            raw_extra.append(g.lappe)
        elif mode in ("mag", "mag_bmh"):
            raw_extra.append(g.mag_node)

    if raw_extra[0].shape[1] > 0 and mode != "lappe":
        stacked = np.vstack(raw_extra)
        if fit_scaler:
            scaler = StandardScaler().fit(stacked)
        scaled = [scaler.transform(arr) for arr in raw_extra]
    else:
        scaled = raw_extra

    x_out = [np.hstack([samples[idx].x_raw, arr]) for idx, arr in zip(indices, scaled)]
    a_out = [samples[idx].adj for idx in indices]
    y_out = [samples[idx].y for idx in indices]
    return x_out, a_out, y_out, scaler


def prepare_global_arrays(
    samples: list[GraphSample],
    indices: np.ndarray,
    scaler: StandardScaler | None = None,
    fit_scaler: bool = False,
):
    g_raw = np.vstack([np.concatenate([samples[idx].mag_global, samples[idx].bmh_global]) for idx in indices])
    if fit_scaler:
        scaler = StandardScaler().fit(g_raw)
    g_scaled = scaler.transform(g_raw)
    return [g_scaled[i : i + 1] for i in range(len(indices))], scaler


def main():
    samples = build_csl_dataset(n=41, skips=(3, 4, 5, 6, 9), samples_per_class=30, seed=42)
    y_all = np.array([g.y for g in samples])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    num_classes = 5

    # Подбираем hidden_dim так, чтобы число параметров отличалось <= 5%
    specs = [
        ("MLP", "raw", 26, False),
        ("GIN", "raw", 26, False),
        ("GIN + Triangles", "tri", 26, False),
        ("GIN + LapPE", "lappe", 26, False),
        ("GIN + Magnitude w(t)", "mag", 26, False),
        ("GIN + Mag + BMH", "mag_bmh", 25, True),
        ("Linear(Mag + BMH)", "linear_only", 0, True),
    ]

    results = []
    for name, mode, hid, use_global in specs:
        te_accs = []
        params_count = 0

        for fold, (tr_val_idx, te_idx) in enumerate(skf.split(np.zeros(len(samples)), y_all)):
            # Делим tr_val на 80% train и 20% val внутри фолда
            skf_val = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + fold)
            sub_tr, sub_va = next(skf_val.split(np.zeros(len(tr_val_idx)), y_all[tr_val_idx]))
            tr_idx = tr_val_idx[sub_tr]
            va_idx = tr_val_idx[sub_va]

            if mode == "linear_only":
                g_tr, g_sc = prepare_global_arrays(samples, tr_idx, fit_scaler=True)
                g_te, _ = prepare_global_arrays(samples, te_idx, scaler=g_sc)
                clf = LogisticRegression(max_iter=1000, random_state=42)
                clf.fit(np.vstack(g_tr), y_all[tr_idx])
                acc = float(clf.score(np.vstack(g_te), y_all[te_idx]))
                params_count = int(clf.coef_.size + clf.intercept_.size)
                te_accs.append(acc)
                continue

            x_tr, a_tr, y_tr, n_sc = prepare_node_arrays(samples, tr_idx, mode, fit_scaler=True)
            x_va, a_va, y_va, _ = prepare_node_arrays(samples, va_idx, mode, scaler=n_sc)
            x_te, a_te, y_te, _ = prepare_node_arrays(samples, te_idx, mode, scaler=n_sc)

            if use_global:
                g_tr, g_sc = prepare_global_arrays(samples, tr_idx, fit_scaler=True)
                g_va, _ = prepare_global_arrays(samples, va_idx, scaler=g_sc)
                g_te, _ = prepare_global_arrays(samples, te_idx, scaler=g_sc)
                g_dim = g_tr[0].shape[1]
            else:
                g_tr = g_va = g_te = None
                g_dim = 0

            in_dim = x_tr[0].shape[1]
            if name == "MLP":
                model = NodeMLPClassifier(in_dim, hid, num_classes, num_layers=3)
            else:
                model = GINClassifier(in_dim, hid, num_classes, num_layers=3, global_dim=g_dim)

            params_count = count_parameters(model)
            lappe_slice = (1, 5) if mode == "lappe" else None
            _, te_acc = train_eval_fold(
                model,
                (x_tr, a_tr, y_tr, g_tr),
                (x_va, a_va, y_va, g_va),
                (x_te, a_te, y_te, g_te),
                epochs=100,
                lr=1e-2,
                lappe_slice=lappe_slice,
                seed=42 + fold,
            )
            te_accs.append(te_acc)

        mean_acc = float(np.mean(te_accs))
        std_acc = float(np.std(te_accs))
        print(f"[CSL] {name:24s} | Params: {params_count:6d} | Test Acc: {mean_acc:.3f} +/- {std_acc:.3f}")
        results.append({"model": name, "params": params_count, "test_acc_mean": mean_acc, "test_acc_std": std_acc})

    with open("results/tables/exp1_csl_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "params", "test_acc_mean", "test_acc_std"])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()