import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GINLayer(nn.Module):
    """Слой GIN (Лекция 4, слайд 28): SUM-агрегация + 2-слойный MLP."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        agg = (1.0 + self.eps) * x + (adj @ x)
        return self.mlp(agg)


class GINClassifier(nn.Module):
    """Классификатор графов на базе GIN с опциональными глобальными признаками."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 3,
        global_dim: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [GINLayer(in_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)]
        )
        self.dropout = dropout
        readout_dim = num_layers * hidden_dim + global_dim
        self.head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        batch_idx: torch.Tensor,
        batch_size: int,
        g_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled_layers = []
        h = x
        for layer in self.layers:
            h = layer(h, adj)
            p = torch.zeros(batch_size, h.size(1), device=h.device, dtype=h.dtype)
            p.index_add_(0, batch_idx, h)
            pooled_layers.append(p)

        out = torch.cat(pooled_layers, dim=1)
        if g_feat is not None:
            out = torch.cat([out, g_feat], dim=1)
        return self.head(out)


class NodeMLPClassifier(nn.Module):
    """
    Полный аналог GINClassifier по глубине и числу параметров,
    но БЕЗ матрицы смежности (только признаки узлов + sum readout).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            d_in = in_dim if i == 0 else hidden_dim
            self.layers.append(
                nn.Sequential(
                    nn.Linear(d_in, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                )
            )
        self.head = nn.Sequential(
            nn.Linear(num_layers * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        batch_idx: torch.Tensor,
        batch_size: int,
        g_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled_layers = []
        h = x
        for layer in self.layers:
            h = layer(h)
            p = torch.zeros(batch_size, h.size(1), device=h.device, dtype=h.dtype)
            p.index_add_(0, batch_idx, h)
            pooled_layers.append(p)
        return self.head(torch.cat(pooled_layers, dim=1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def collate_graphs(
    x_list: list[np.ndarray],
    adj_list: list[np.ndarray],
    y_list: list[int],
    g_list: list[np.ndarray] | None = None,
):
    """Упаковывает батч графов в одну блочно-диагональную матрицу смежности."""
    total_n = sum(a.shape[0] for a in adj_list)
    adj_block = np.zeros((total_n, total_n), dtype=np.float32)
    batch_idx = np.zeros(total_n, dtype=np.int64)

    offset = 0
    for b, a in enumerate(adj_list):
        n = a.shape[0]
        adj_block[offset : offset + n, offset : offset + n] = a
        batch_idx[offset : offset + n] = b
        offset += n

    X_t = torch.tensor(np.vstack(x_list), dtype=torch.float32)
    A_t = torch.tensor(adj_block, dtype=torch.float32)
    B_t = torch.tensor(batch_idx, dtype=torch.long)
    Y_t = torch.tensor(y_list, dtype=torch.long)
    G_t = torch.tensor(np.vstack(g_list), dtype=torch.float32) if g_list is not None else None
    return X_t, A_t, B_t, Y_t, G_t


def train_eval_fold(
    model: nn.Module,
    tr_data: tuple,
    va_data: tuple,
    te_data: tuple,
    epochs: int = 120,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    lappe_slice: tuple[int, int] | None = None,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Обучает модель по train, выбирает лучший чекпоинт СТРОГО по validation,
    и один раз оценивает на test (без утечки!).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    x_tr, a_tr, y_tr, g_tr = tr_data
    x_va, a_va, y_va, g_va = va_data
    x_te, a_te, y_te, g_te = te_data

    va_batch = collate_graphs(x_va, a_va, y_va, g_va)
    te_batch = collate_graphs(x_te, a_te, y_te, g_te)

    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_state = None
    n_tr = len(y_tr)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            bx = [x_tr[i] for i in idx]
            ba = [a_tr[i] for i in idx]
            by = [y_tr[i] for i in idx]
            bg = [g_tr[i] for i in idx] if g_tr is not None else None
            X_t, A_t, B_t, Y_t, G_t = collate_graphs(bx, ba, by, bg)

            # Случайная смена знаков для честного LapPE при обучении
            if lappe_slice is not None:
                c0, c1 = lappe_slice
                k_lap = c1 - c0
                signs = (torch.randint(0, 2, (len(idx), k_lap)) * 2 - 1).float()
                X_t = X_t.clone()
                X_t[:, c0:c1] = X_t[:, c0:c1] * signs[B_t]

            optimizer.zero_grad()
            logits = model(X_t, A_t, B_t, len(idx), G_t)
            loss = criterion(logits, Y_t)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            X_v, A_v, B_v, Y_v, G_v = va_batch
            v_logits = model(X_v, A_v, B_v, len(y_va), G_v)
            v_loss = float(criterion(v_logits, Y_v).item())
            v_acc = float((v_logits.argmax(dim=1) == Y_v).float().mean().item())
            if v_acc > best_val_acc or (v_acc == best_val_acc and v_loss < best_val_loss):
                best_val_acc = v_acc
                best_val_loss = v_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        X_e, A_e, B_e, Y_e, G_e = te_batch
        t_logits = model(X_e, A_e, B_e, len(y_te), G_e)
        t_acc = float((t_logits.argmax(dim=1) == Y_e).float().mean().item())
    return best_val_acc, t_acc