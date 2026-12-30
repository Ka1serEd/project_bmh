import numpy as np
from scipy.sparse.csgraph import floyd_warshall, connected_components


def shortest_path_matrix(adj_or_weights: np.ndarray, weighted: bool = False) -> np.ndarray:
    """Вычисляет матрицу кратчайших расстояний D (0 на диагонали, inf при отсутствии пути)."""
    dist = floyd_warshall(adj_or_weights, directed=False, unweighted=not weighted)
    np.fill_diagonal(dist, 0.0)
    return dist


def compute_leinster_weights(
    dist: np.ndarray,
    scales: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    reg: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Для заданной матрицы расстояний D и списка масштабов t вычисляет:
      - W_node: (n, len(scales)) — узловые веса w(t) = (Z(t) + reg*I)^{-1} 1
      - mags:   (len(scales),)    — магнитуды графа |G|_t = sum_i w_i(t)
      - conds:  (len(scales),)    — числа обусловленности kappa(Z(t))
    """
    n = dist.shape[0]
    ones = np.ones(n, dtype=np.float64)
    eye = np.eye(n, dtype=np.float64)

    W_node = np.zeros((n, len(scales)), dtype=np.float64)
    mags = np.zeros(len(scales), dtype=np.float64)
    conds = np.zeros(len(scales), dtype=np.float64)

    for idx, t in enumerate(scales):
        Z = np.exp(-t * dist)  # exp(-inf) = 0.0
        conds[idx] = float(np.linalg.cond(Z))
        w = np.linalg.solve(Z + reg * eye, ones)
        W_node[:, idx] = w
        mags[idx] = float(np.sum(w))

    return W_node, mags, conds


def sparse_rank_mod_p(cols: list[dict[int, int]], p: int = 32749) -> int:
    """Точный ранг разреженной матрицы граничного оператора B_2 над полем F_p."""
    pivots: dict[int, dict[int, int]] = {}
    for col in cols:
        c = {r: v % p for r, v in col.items() if v % p != 0}
        while c:
            low = max(c.keys())
            if low not in pivots:
                inv = pow(c[low], -1, p)
                pivots[low] = {r: (v * inv) % p for r, v in c.items()}
                break
            c_prev = pivots[low]
            factor = c[low]
            for r, val in c_prev.items():
                nv = (c.get(r, 0) - factor * val) % p
                if nv == 0:
                    c.pop(r, None)
                else:
                    c[r] = nv
    return len(pivots)


def compute_bmh_betti(
    dist: np.ndarray,
    r_grid: tuple[float, ...] = (1.0, 2.0, 3.0),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Вычисляет размытые числа Бетти BMH_0(r) и BMH_1(r) на сетке масштабов r:
      beta_0(r) = число слабо связных компонент графа пар D_{uv} <= r
      beta_1(r) = (m_1(r) - n + beta_0(r)) - rk(B_2(r))
    """
    n = dist.shape[0]
    off_diag = ~np.eye(n, dtype=bool)
    min_off = np.min(dist[off_diag]) if n > 1 else np.inf
    b0_list, b1_list = [], []

    for r in r_grid:
        adj_r = (dist <= r + 1e-12) & off_diag
        edges = list(zip(*np.where(adj_r)))
        m1 = len(edges)

        b0, _ = connected_components(adj_r.astype(int), directed=True, connection="weak")
        b0_list.append(float(b0))

        # Если даже 2-шаговые тройки длиннее r, то C_2(r) гарантированно пусто
        if 2.0 * min_off > r + 1e-12 or m1 == 0:
            b1_list.append(float(m1 - n + b0))
            continue

        edge_idx = {e: i for i, e in enumerate(edges)}
        # Строим столбцы разреженной матрицы B_2(u, v, w) = (v,w) - (u,w) + (u,v)
        cols: list[dict[int, int]] = []
        for u, v in edges:
            d_uv = dist[u, v]
            for w in range(n):
                if w == v:
                    continue
                d_vw = dist[v, w]
                if np.isfinite(d_vw) and d_uv + d_vw <= r + 1e-12:
                    if u == w or (u, w) in edge_idx:
                        col: dict[int, int] = {}
                        idx_vw = edge_idx[(v, w)]
                        idx_uv = edge_idx[(u, v)]
                        col[idx_vw] = col.get(idx_vw, 0) + 1
                        col[idx_uv] = col.get(idx_uv, 0) + 1
                        if u != w:
                            idx_uw = edge_idx[(u, w)]
                            col[idx_uw] = col.get(idx_uw, 0) - 1
                        cols.append(col)

        rk_b2 = sparse_rank_mod_p(cols) if cols else 0
        b1_list.append(float((m1 - n + b0) - rk_b2))

    return np.array(b0_list, dtype=np.float64), np.array(b1_list, dtype=np.float64)


def compute_triangle_features(adj: np.ndarray) -> np.ndarray:
    """Возвращает (n, 2): [степень вершины, число треугольников через вершину]."""
    deg = adj.sum(axis=1)
    a3_diag = np.diag(adj @ adj @ adj)
    tris = 0.5 * a3_diag
    return np.stack([deg, tris], axis=1).astype(np.float64)


def compute_lappe(adj: np.ndarray, k: int = 4) -> np.ndarray:
    """
    Первые k нетривиальных собственных векторов симметричного нормализованного лапласиана
    L_sym = I - D^{-1/2} A D^{-1/2} (как в Лекции 4, слайд 14).
    """
    n = adj.shape[0]
    deg = adj.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    D_inv = np.diag(inv_sqrt)
    L_sym = np.eye(n) - D_inv @ adj @ D_inv
    _, eigvecs = np.linalg.eigh(L_sym)

    out = np.zeros((n, k), dtype=np.float64)
    take = min(k, max(0, n - 1))
    if take > 0:
        out[:, :take] = eigvecs[:, 1 : 1 + take]
    return out