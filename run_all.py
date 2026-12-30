import os
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    os.chdir(ROOT)
    for folder in ["data", "results/figures", "results/tables"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    scripts = [
        "scripts/01_math_sanity_checks.py",
        "scripts/02_exp1_csl_1wl.py",
        "scripts/03_exp2_mutag_cv.py",
        "scripts/04_exp3_ablations_cora.py",
        "scripts/05_plot_summary.py",
    ]

    for script in scripts:
        print(f"\n{'=' * 60}")
        print(f"Running {script} ...")
        print("=" * 60)
        subprocess.run([sys.executable, script], cwd=str(ROOT), env=env, check=True)

    print("\nDONE! Смотри результаты в results/tables/ и results/figures/")


if __name__ == "__main__":
    main()