import os
import sys
import time
import json
import pickle
import urllib.request
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets import load_mutag, make_csl_graph
from src.magnitude_features import (
    shortest_path_matrix,
    compute_leinster_weights,
    compute_bmh_betti,
)


def experiment_gershgorin_and_noise():
    """Проверяет число обусловленности Z(t) и интегральную устойчивость BMH при шуме в весах."""
    samples = load_mutag("data")[:25]
    t_vals = [0.2, 0.5, 1.0, 2.0, 3.0, 4.0]
    mean_conds = []
    for t in t_vals:
        cs = []
        for g in samples:
            d = shortest_path_matrix(g.adj)
            _, _, conds = compute_leinster_weights(d, scales=(t,), reg=0.0)
            cs.append(conds[0])
        mean_conds.append(float(np.median(cs)))

    rng = np.random.default_rng(123)
    r_grid = tuple(np.linspace(0.5, 3.2, 28))
    sigmas = [0.0, 0.02, 0.05, 0.10]
    bmh_drift = []
    for sig in sigmas:
        diffs = []
        for g in samples[:15]:
            d0 = shortest_path_matrix(g.adj)
            _, b1_0 = compute_bmh_betti(d0, r_grid=r_grid)
            noise = rng.normal(0.0, sig, size=g.adj.shape)
            noise = 0.5 * (noise + noise.T)
            W_noisy = np.where(g.adj > 0, np.maximum(1.0 + noise, 0.1), 0.0)
            d_noisy = shortest_path_matrix(W_noisy, weighted=True)
            _, b1_noisy = compute_bmh_betti(d_noisy, r_grid=r_grid)
            # Площадь (среднее по мелкой сетке) — отражает горизонтальный сдвиг по теореме Оттер
            diffs.append(float(np.mean(np.abs(b1_noisy - b1_0))))
        bmh_drift.append(float(np.mean(diffs)))

    return {
        "t_vals": t_vals,
        "median_cond_Z": mean_conds,
        "noise_sigmas": sigmas,
        "bmh_b1_mean_abs_shift": bmh_drift,
    }


def experiment_runtime_scaling():
    """Измеряет время вычисления w(t) и BMH при росте числа вершин n."""
    ns = [10, 20, 30, 45, 60]
    t_mag, t_bmh = [], []
    for n in ns:
        adj = make_csl_graph(n, 3)
        t0 = time.perf_counter()
        d = shortest_path_matrix(adj)
        compute_leinster_weights(d)
        t_mag.append(float((time.perf_counter() - t0) * 1000.0))  # ms

        t1 = time.perf_counter()
        compute_bmh_betti(d, r_grid=(1.0, 2.0))
        t_bmh.append(float((time.perf_counter() - t1) * 1000.0))  # ms
    return {"n_nodes": ns, "mag_ms": t_mag, "bmh_r12_ms": t_bmh}


def load_planetoid_cora(data_dir: str = "data/cora"):
    os.makedirs(data_dir, exist_ok=True)
    base_url = "https://github.com/kimiyoung/planetoid/raw/master/data/"
    names = ["x", "tx", "allx", "y", "ty", "ally", "graph", "test.index"]
    objs = {}
    for name in names:
        fname = f"ind.cora.{name}"
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            print(f"[DATA] Downloading {fname} ...")
            urllib.request.urlretrieve(base_url + fname, fpath)
        if name == "test.index":
            objs[name] = np.loadtxt(fpath, dtype=int)
        else:
            with open(fpath, "rb") as f:
                objs[name] = pickle.load(f, encoding="latin1")

    test_idx_reorder = objs["test.index"]
    test_idx_range = np.sort(test_idx_reorder)

    features = sp.vstack((objs["allx"], objs["tx"])).tolil()
    features[test_idx_reorder, :] = features[test_idx_range, :]
    X = features.toarray().astype(np.float32)

    labels = np.vstack((objs["ally"], objs["ty"]))
    labels[test_idx_reorder, :] = labels[test_idx_range, :]
    y = np.argmax(labels, axis=1).astype(np.int64)

    n = X.shape[0]
    adj_list = objs["graph"]
    rows, cols = [], []
    for u, nbrs in adj_list.items():
        for v in nbrs:
            if u != v:
                rows.extend([u, v])
                cols.extend([v, u])
    A = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32).tocsr()

    idx_train = np.arange(140)
    idx_val = np.arange(140, 640)
    idx_test = test_idx_range
    return A, X, y, adj_list, idx_train, idx_val, idx_test


def compute_ego_magnitude_cora(adj_list, n: int, scales=(0.5, 1.0, 2.0)):
    """Вычисляет веса Лейнстера центрального узла в его 2-hop эго-графе."""
    ego_feats = np.zeros((n, len(scales)), dtype=np.float32)
    for i in range(n):
        hop1 = set(adj_list[i])
        hop2 = set()
        for u in hop1:
            hop2.update(adj_list[u])
        nodes = sorted({i} | hop1 | hop2)
        m = len(nodes)
        pos = {u: idx for idx, u in enumerate(nodes)}
        c_idx = pos[i]
        adj_ego = np.zeros((m, m), dtype=np.float64)
        for u in nodes:
            iu = pos[u]
            for v in adj_list[u]:
                if v in pos and u != v:
                    adj_ego[iu, pos[v]] = 1.0
        dist = shortest_path_matrix(adj_ego)
        w_ego, _, _ = compute_leinster_weights(dist, scales=scales)
        ego_feats[i] = w_ego[c_idx].astype(np.float32)
    return ego_feats


class TwoLayerGCN(nn.Module):
    """Точный аналог GCN из Лекции 4, слайд 46."""

    def __init__(self, in_dim: int, hid_dim: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hid_dim, bias=True)
        self.w2 = nn.Linear(hid_dim, num_classes, bias=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        h = torch.sparse.mm(P, x)
        h = F.relu(self.w1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.w2(torch.sparse.mm(P, h))


def train_cora_gcn(X_np: np.ndarray, P_sp: torch.Tensor, y_np: np.ndarray, tr_idx, va_idx, te_idx, seed=42):
    torch.manual_seed(seed)
    X_t = torch.tensor(X_np, dtype=torch.float32)
    Y_t = torch.tensor(y_np, dtype=torch.long)
    model = TwoLayerGCN(X_np.shape[1], 64, int(y_np.max()) + 1, dropout=0.5)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val = -1.0
    best_state = None
    for _ in range(100):
        model.train()
        opt.zero_grad()
        out = model(X_t, P_sp)
        loss = F.cross_entropy(out[tr_idx], Y_t[tr_idx])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_t, P_sp)
            va_acc = float((logits[va_idx].argmax(1) == Y_t[va_idx]).float().mean().item())
            if va_acc > best_val:
                best_val = va_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(X_t, P_sp)
        te_acc = float((logits[te_idx].argmax(1) == Y_t[te_idx]).float().mean().item())
    return best_val, te_acc


def experiment_cora():
    try:
        A, X, y, adj_list, tr_idx, va_idx, te_idx = load_planetoid_cora()
    except Exception as exc:
        print(f"[WARN] Skipping Cora test (offline/download issue): {exc}")
        return {"skipped": True, "reason": str(exc)}

    n = A.shape[0]
    A_tilde = A + sp.eye(n, dtype=np.float32)
    deg = np.array(A_tilde.sum(axis=1)).flatten()
    d_inv_sqrt = sp.diags(np.power(deg, -0.5))
    P = (d_inv_sqrt @ A_tilde @ d_inv_sqrt).tocoo()
    indices = torch.tensor(np.vstack([P.row, P.col]), dtype=torch.long)
    values = torch.tensor(P.data, dtype=torch.float32)
    P_t = torch.sparse_coo_tensor(indices, values, P.shape).coalesce()

    val_base, test_base = train_cora_gcn(X, P_t, y, tr_idx, va_idx, te_idx, seed=42)

    t0 = time.perf_counter()
    ego_w = compute_ego_magnitude_cora(adj_list, n)
    ego_time = float(time.perf_counter() - t0)
    sc = StandardScaler().fit(ego_w[tr_idx])
    X_aug = np.hstack([X, sc.transform(ego_w)]).astype(np.float32)
    val_aug, test_aug = train_cora_gcn(X_aug, P_t, y, tr_idx, va_idx, te_idx, seed=42)

    print(f"[Cora] Base GCN Test Acc: {test_base:.4f} | GCN + 2-hop Ego-Mag Test Acc: {test_aug:.4f} (ego prep: {ego_time:.2f}s)")
    return {
        "skipped": False,
        "base_gcn_val": val_base,
        "base_gcn_test": test_base,
        "ego_mag_gcn_val": val_aug,
        "ego_mag_gcn_test": test_aug,
        "ego_compute_sec": ego_time,
    }


def main():
    res_stab = experiment_gershgorin_and_noise()
    print("[Stability]", res_stab)
    res_time = experiment_runtime_scaling()
    print("[Scaling]", res_time)
    res_cora = experiment_cora()

    out = {"stability_and_noise": res_stab, "runtime_scaling": res_time, "cora_control": res_cora}
    with open("results/tables/exp3_ablations.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()