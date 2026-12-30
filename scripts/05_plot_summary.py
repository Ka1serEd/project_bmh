import os
import csv
import json
import numpy as np
import matplotlib.pyplot as plt


def read_csv_metrics(path: str):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "model": r["model"],
                    "params": int(r["params"]),
                    "mean": float(r["test_acc_mean"]),
                    "std": float(r["test_acc_std"]),
                }
            )
    return rows


def plot_bar_results(rows, title: str, out_path: str, chance_level: float | None = None):
    names = [r["model"] for r in rows]
    means = [r["mean"] * 100.0 for r in rows]
    stds = [r["std"] * 100.0 for r in rows]
    params = [r["params"] for r in rows]

    colors = []
    for n in names:
        if "Mag" in n or "BMH" in n:
            colors.append("#183662" if "GIN" in n else "#1e7054")
        else:
            colors.append("#8d99ae")

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, means, xerr=stds, color=colors, edgecolor="black", linewidth=0.6, capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{n}\n({p:,} params)" for n, p in zip(names, params)], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Test Accuracy (%)")
    ax.set_xlim(0, 112)
    ax.set_title(title, fontsize=12)

    if chance_level is not None:
        ax.axvline(chance_level * 100.0, color="#a82e2e", ls="--", lw=1.4, label=f"Random guess ({chance_level*100:.0f}%)")
        ax.legend(loc="upper right")

    for b, m, s in zip(bars, means, stds):
        ax.text(min(m + s + 1.5, 103), b.get_y() + b.get_height() / 2, f"{m:.1f}%", va="center", fontsize=9)

    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_diagnostics(json_path: str, out_path: str):
    with open(json_path, "r") as f:
        data = json.load(f)

    stab = data["stability_and_noise"]
    scal = data["runtime_scaling"]
    cora = data["cora_control"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)

    # A: Число обусловленности Z(t) (теорема Гершгорина)
    ax = axes[0]
    ax.semilogy(stab["t_vals"], stab["median_cond_Z"], marker="o", lw=2.2, color="#183662")
    ax.axvline(np.log(17), color="#a82e2e", ls="--", lw=1.4, label=r"Gershgorin bound $\ln(n-1)$")
    ax.set_xlabel("Scale $t$")
    ax.set_ylabel(r"Median $\kappa(Z(t))$ (log scale)")
    ax.set_title("A. Conditioning of $Z(t)$ on MUTAG")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # B: Сдвиг BMH при шуме в весах рёбер
    ax = axes[1]
    ax.plot(stab["noise_sigmas"], stab["bmh_b1_mean_abs_shift"], marker="s", lw=2.2, color="#1e7054")
    ax.set_xlabel(r"Edge weight noise $\sigma$")
    ax.set_ylabel(r"Mean $|\Delta \beta_1^{\mathrm{BMH}}(r)|$")
    ax.set_title("B. BMH Stability under Edge Noise")
    ax.grid(alpha=0.25)

    # C: Время вычисления (O(n^3)) + подпись по Cora
    ax = axes[2]
    ax.plot(scal["n_nodes"], scal["mag_ms"], marker="o", lw=2.2, color="#183662", label="Leinster $w(t)$")
    ax.plot(scal["n_nodes"], scal["bmh_r12_ms"], marker="^", lw=2.2, color="#d97706", label="BMH ($r=1,2$)")
    ax.set_xlabel("Number of vertices $n$")
    ax.set_ylabel("Runtime per graph (ms)")
    title_c = "C. Computational Scaling"
    if not cora.get("skipped", True):
        title_c += f"\n(Cora: GCN {cora['base_gcn_test']*100:.1f}% vs +EgoMag {cora['ego_mag_gcn_test']*100:.1f}%)"
    ax.set_title(title_c, fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    os.makedirs("results/figures", exist_ok=True)
    csl_rows = read_csv_metrics("results/tables/exp1_csl_metrics.csv")
    mutag_rows = read_csv_metrics("results/tables/exp2_mutag_metrics.csv")

    plot_bar_results(
        csl_rows,
        "Exp 1: CSL 4-Regular 1-WL Benchmark (5-Fold CV, Parameter-Matched)",
        "results/figures/fig1_exp1_csl.png",
        chance_level=0.20,
    )
    plot_bar_results(
        mutag_rows,
        "Exp 2: MUTAG Molecular Classification (10-Fold CV, Parameter-Matched)",
        "results/figures/fig2_exp2_mutag.png",
        chance_level=None,
    )
    plot_diagnostics("results/tables/exp3_ablations.json", "results/figures/fig3_exp3_diagnostics.png")
    print("All figures saved to results/figures/")


if __name__ == "__main__":
    main()