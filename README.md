# Leinster Magnitude and Blurred Magnitude Homology for GNNs

Final project for AI Through the Lens of Mathematics, Team 5010(Eduard Begliarov).

This project tests whether permutation-equivariant metric features—Leinster's node magnitude weights $w(t) = Z(t)^{-1}\mathbf{1}$ and Blurred Magnitude Homology (BMH) Betti numbers $\beta_0^{\mathrm{BMH}}(r), \beta_1^{\mathrm{BMH}}(r)$—break the 1-WL expressivity limit of standard MPNNs (Lecture 4, Slide 29) and whether they help on real molecular and citation graphs.

## Repository Structure

```text
project_bmh/
├── run_all.py                  # Runs all 5 scripts end-to-end
├── requirements.txt            # Python dependencies
├── README.md
├── .gitignore
├── final_report.pdf            # Written final report
├── defense_presentation.pdf    # Defense slides (9 slides)
├── src/
│   ├── magnitude_features.py   # Shortest paths, w(t), |G|_t, BMH (F_32749), triangles, LapPE
│   ├── datasets.py             # CSL, cycle pairs, Rook/Shrikhande, MUTAG loader
│   └── models.py               # Pure PyTorch GIN, NodeMLP, block-diagonal batching
├── scripts/
│   ├── 01_math_sanity_checks.py
│   ├── 02_exp1_csl_1wl.py
│   ├── 03_exp2_mutag_cv.py
│   ├── 04_exp3_ablations_cora.py
│   └── 05_plot_summary.py
└── results/
    ├── tables/                 # JSON and CSV outputs
    └── figures/                # Generated PNG figures

Tested on Windows / Python 3.13 (CPU-only PyTorch is sufficient and faster for small graphs):

Setup and Reproduction

pip install numpy scipy scikit-learn matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu
python run_all.py

