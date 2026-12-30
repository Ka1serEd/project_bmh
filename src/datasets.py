import os
import zipfile
import urllib.request
from dataclasses import dataclass
import numpy as np

from src.magnitude_features import (
    shortest_path_matrix,
    compute_leinster_weights,
    compute_bmh_betti,
    compute_triangle_features,
    compute_lappe,
)


@dataclass
class GraphSample:
    adj: np.ndarray
    x_raw: np.ndarray
    y: int
    tri: np.ndarray = None
    lappe: np.ndarray = None
    mag_node: np.ndarray = None
    mag_global: np.ndarray = None
    bmh_global: np.ndarray = None


def precompute_graph_features(
    samples: list[GraphSample],
    scales: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    r_grid: tuple[float, ...] = (1.0, 2.0, 3.0),
    lappe_k: int = 4,
) -> list[GraphSample]:
    """Считает все структурные признаки поодиночке для каждого графа (без утечки между графами)."""
    for g in samples:
        dist = shortest_path_matrix(g.adj, weighted=False)
        w_node, mags, _ = compute_leinster_weights(dist, scales=scales)
        b0, b1 = compute_bmh_betti(dist, r_grid=r_grid)
        g.tri = compute_triangle_features(g.adj)
        g.lappe = compute_lappe(g.adj, k=lappe_k)
        g.mag_node = w_node
        g.mag_global = mags
        g.bmh_global = np.concatenate([b0, b1])
    return samples


def make_cycle_graph(n: int) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        j = (i + 1) % n
        adj[i, j] = adj[j, i] = 1.0
    return adj


def make_disjoint_union(adjs: list[np.ndarray]) -> np.ndarray:
    total = sum(a.shape[0] for a in adjs)
    out = np.zeros((total, total), dtype=np.float64)
    offset = 0
    for a in adjs:
        m = a.shape[0]
        out[offset : offset + m, offset : offset + m] = a
        offset += m
    return out


def make_csl_graph(n: int, skip: int) -> np.ndarray:
    adj = make_cycle_graph(n)
    for i in range(n):
        j = (i + skip) % n
        adj[i, j] = adj[j, i] = 1.0
    return adj


def make_rook_4x4() -> np.ndarray:
    """Граф ладей K_4 □ K_4 (16 вершин, сильно регулярный (16, 6, 2, 2))."""
    adj = np.zeros((16, 16), dtype=np.float64)
    for x1 in range(4):
        for y1 in range(4):
            u = 4 * x1 + y1
            for x2 in range(4):
                for y2 in range(4):
                    v = 4 * x2 + y2
                    if u != v and (x1 == x2 or y1 == y2):
                        adj[u, v] = 1.0
    return adj


def make_shrikhande() -> np.ndarray:
    """Граф Шриханде (16 вершин, те же параметры (16, 6, 2, 2), что у K_4 □ K_4)."""
    adj = np.zeros((16, 16), dtype=np.float64)
    shifts = [(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)]
    for x in range(4):
        for y in range(4):
            u = 4 * x + y
            for dx, dy in shifts:
                v = 4 * ((x + dx) % 4) + ((y + dy) % 4)
                adj[u, v] = 1.0
    return adj


def build_csl_dataset(
    n: int = 41,
    skips: tuple[int, ...] = (3, 4, 5, 6, 9),
    samples_per_class: int = 30,
    seed: int = 42,
) -> list[GraphSample]:
    """
    Генерирует датасет Circular Skip Links (4-регулярные графы без треугольников).
    Все образцы случайно переставляются по индексам вершин.
    """
    rng = np.random.default_rng(seed)
    samples: list[GraphSample] = []

    for cls_idx, s in enumerate(skips):
        base_adj = make_csl_graph(n, s)
        # Вычисляем признаки один раз и затем переставляем вместе с графом (ускоряет генерацию)
        dist = shortest_path_matrix(base_adj, weighted=False)
        w_node, mags, _ = compute_leinster_weights(dist)
        b0, b1 = compute_bmh_betti(dist)
        tri = compute_triangle_features(base_adj)

        for _ in range(samples_per_class):
            perm = rng.permutation(n)
            adj_p = base_adj[np.ix_(perm, perm)]
            # LapPE считаем заново на переставленном графе (проверка реальной неустойчивости базиса)
            lappe_p = compute_lappe(adj_p, k=4)
            samples.append(
                GraphSample(
                    adj=adj_p,
                    x_raw=np.ones((n, 1), dtype=np.float64),
                    y=cls_idx,
                    tri=tri[perm],
                    lappe=lappe_p,
                    mag_node=w_node[perm],
                    mag_global=mags.copy(),
                    bmh_global=np.concatenate([b0, b1]),
                )
            )
    return samples


def load_mutag(data_dir: str = "data") -> list[GraphSample]:
    """
    Загружает реальный молекулярный датасет MUTAG (188 графов, 7 типов атомов)
    из официального архива TUDataset.
    """
    mutag_dir = os.path.join(data_dir, "MUTAG")
    zip_path = os.path.join(data_dir, "MUTAG.zip")
    os.makedirs(data_dir, exist_ok=True)

    urls = [
        "https://www.chrsmrrs.com/graphkerneldatasets/MUTAG.zip",
        "https://ls11-www.cs.tu-dortmund.de/people/morris/graphkerneldatasets/MUTAG.zip",
    ]
    if not os.path.exists(os.path.join(mutag_dir, "MUTAG_A.txt")):
        if not os.path.exists(zip_path):
            downloaded = False
            for url in urls:
                try:
                    print(f"[DATA] Downloading MUTAG from {url} ...")
                    urllib.request.urlretrieve(url, zip_path)
                    downloaded = True
                    break
                except Exception as exc:
                    print(f"[WARN] Failed {url}: {exc}")
            if not downloaded:
                raise RuntimeError("Could not download MUTAG.zip. Place it in data/MUTAG.zip manually.")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    edges_raw = np.loadtxt(os.path.join(mutag_dir, "MUTAG_A.txt"), delimiter=",", dtype=int)
    graph_ind = np.loadtxt(os.path.join(mutag_dir, "MUTAG_graph_indicator.txt"), dtype=int)
    node_labels = np.loadtxt(os.path.join(mutag_dir, "MUTAG_node_labels.txt"), dtype=int)
    graph_labels = np.loadtxt(os.path.join(mutag_dir, "MUTAG_graph_labels.txt"), dtype=int)

    num_node_classes = int(node_labels.max()) + 1  # 7 для MUTAG
    num_graphs = len(graph_labels)

    # Индексируем узлы по графам (в TUDataset ID 1-based)
    node_lists: dict[int, list[int]] = {g_id: [] for g_id in range(1, num_graphs + 1)}
    for node_0idx, g_id in enumerate(graph_ind):
        node_lists[int(g_id)].append(node_0idx)

    # Распределяем рёбра по графам
    edge_lists: dict[int, list[tuple[int, int]]] = {g_id: [] for g_id in range(1, num_graphs + 1)}
    local_map: dict[int, tuple[int, int]] = {}
    for g_id, nodes in node_lists.items():
        for local_idx, global_0idx in enumerate(nodes):
            local_map[global_0idx] = (g_id, local_idx)

    for u1, v1 in edges_raw:
        u0, v0 = int(u1) - 1, int(v1) - 1
        g_u, lu = local_map[u0]
        g_v, lv = local_map[v0]
        if g_u == g_v and lu != lv:
            edge_lists[g_u].append((lu, lv))

    samples: list[GraphSample] = []
    for g_id in range(1, num_graphs + 1):
        nodes = node_lists[g_id]
        n = len(nodes)
        adj = np.zeros((n, n), dtype=np.float64)
        for lu, lv in edge_lists[g_id]:
            adj[lu, lv] = 1.0
            adj[lv, lu] = 1.0

        x = np.zeros((n, num_node_classes), dtype=np.float64)
        for local_idx, global_0idx in enumerate(nodes):
            x[local_idx, int(node_labels[global_0idx])] = 1.0

        y = 1 if int(graph_labels[g_id - 1]) > 0 else 0
        samples.append(GraphSample(adj=adj, x_raw=x, y=y))

    return precompute_graph_features(samples)