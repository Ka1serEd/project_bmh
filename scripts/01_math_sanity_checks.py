import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.magnitude_features import (
    shortest_path_matrix,
    compute_leinster_weights,
    compute_bmh_betti,
)
from src.datasets import (
    make_cycle_graph,
    make_disjoint_union,
    make_csl_graph,
    make_rook_4x4,
    make_shrikhande,
)
from src.models import GINClassifier, collate_graphs


def check_permutation_equivariance():
    rng = np.random.default_rng(7)
    adj = make_csl_graph(19, 4)
    n = adj.shape[0]
    perm = rng.permutation(n)
    P = np.eye(n)[perm]
    adj_p = P @ adj @ P.T

    d1 = shortest_path_matrix(adj)
    d2 = shortest_path_matrix(adj_p)
    w1, m1, _ = compute_leinster_weights(d1)
    w2, m2, _ = compute_leinster_weights(d2)
    b0_1, b1_1 = compute_bmh_betti(d1)
    b0_2, b1_2 = compute_bmh_betti(d2)

    err_w = float(np.max(np.abs(w2 - P @ w1)))
    err_m = float(np.max(np.abs(m2 - m1)))
    err_b = float(np.max(np.abs(b1_2 - b1_1)) + np.max(np.abs(b0_2 - b0_1)))

    # Проверка end-to-end модели GIN + Magnitude
    torch.manual_seed(0)
    x_raw = rng.normal(size=(n, 3))
    model = GINClassifier(in_dim=3 + w1.shape[1], hidden_dim=16, num_classes=2, global_dim=10)
    model.eval()
    g1 = np.concatenate([m1, b0_1, b1_1])
    g2 = np.concatenate([m2, b0_2, b1_2])
    with torch.no_grad():
        X1, A1, B1, _, G1 = collate_graphs([np.hstack([x_raw, w1])], [adj], [0], [g1])
        X2, A2, B2, _, G2 = collate_graphs([np.hstack([P @ x_raw, w2])], [adj_p], [0], [g2])
        out1 = model(X1, A1, B1, 1, G1)
        out2 = model(X2, A2, B2, 1, G2)
        err_gin = float(torch.max(torch.abs(out1 - out2)).item())

    return {
        "max_err_weights_Pw": err_w,
        "max_err_magnitude": err_m,
        "max_err_bmh": err_b,
        "max_err_gin_end_to_end": err_gin,
    }


def inspect_pair(name_a: str, adj_a: np.ndarray, name_b: str, adj_b: np.ndarray):
    da = shortest_path_matrix(adj_a)
    db = shortest_path_matrix(adj_b)
    wa, ma, _ = compute_leinster_weights(da)
    wb, mb, _ = compute_leinster_weights(db)
    b0a, b1a = compute_bmh_betti(da)
    b0b, b1b = compute_bmh_betti(db)

    print(f"\n--- {name_a} vs {name_b} ---")
    print(f"  |G|_t (t=0.5,1,2,4) {name_a}: {np.round(ma, 4)}")
    print(f"  |G|_t (t=0.5,1,2,4) {name_b}: {np.round(mb, 4)}")
    print(f"  BMH beta_1 (r=1,2,3) {name_a}: {b1a}")
    print(f"  BMH beta_1 (r=1,2,3) {name_b}: {b1b}")
    return {
        "mag_diff_l1": float(np.sum(np.abs(ma - mb))),
        "bmh_b1_a": b1a.tolist(),
        "bmh_b1_b": b1b.tolist(),
    }


def main():
    perm_res = check_permutation_equivariance()
    print("Permutation symmetry errors:", perm_res)

    c6 = make_cycle_graph(6)
    k3_x2 = make_disjoint_union([make_cycle_graph(3), make_cycle_graph(3)])
    r1 = inspect_pair("C_6", c6, "2*K_3", k3_x2)

    c10 = make_cycle_graph(10)
    c5_x2 = make_disjoint_union([make_cycle_graph(5), make_cycle_graph(5)])
    r2 = inspect_pair("C_10", c10, "2*C_5", c5_x2)

    rook = make_rook_4x4()
    shrik = make_shrikhande()
    r3 = inspect_pair("Rook_4x4", rook, "Shrikhande", shrik)

    # Проверка различимости 5 классов CSL(41, s)
    csl_table = {}
    print("\n--- CSL(41, s) invariants ---")
    for s in (3, 4, 5, 6, 9):
        adj = make_csl_graph(41, s)
        d = shortest_path_matrix(adj)
        _, m, _ = compute_leinster_weights(d)
        b0, b1 = compute_bmh_betti(d)
        csl_table[str(s)] = {"mag": m.tolist(), "bmh_b1": b1.tolist()}
        print(f"  s={s}: |G|_1={m[1]:.4f}, |G|_0.5={m[0]:.4f}, b1={b1}")

    out = {
        "permutation_checks": perm_res,
        "C6_vs_2K3": r1,
        "C10_vs_2C5": r2,
        "Rook_vs_Shrikhande_limitation": r3,
        "CSL_classes": csl_table,
    }
    with open("results/tables/sanity_checks.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()