[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25042001.svg)](https://doi.org/10.5281/zenodo.25042001)

# Classical ML vs. Quantum Kernel Classifiers for Network Intrusion Detection

Code and result artifacts for the paper:

> **Classical Machine Learning vs. Quantum Kernel Classifiers for Network Intrusion Detection: Kernel Geometry, Threshold Calibration, and NISQ Noise Sensitivity**
> Aryan Sanjay Patil, Atharva College of Engineering (University of Mumbai)

We benchmark unentangled (Z-map) and entangled (ZZ-map) QSVCs against SVM-RBF, Random Forest, and XGBoost on NSL-KDD at 4 and 8 qubits, under PCA and Mutual Information compression, over five stratified seeds. We also run a 512-shot noisy density-matrix stress test.

## Repository Structure

| File | What it does | Paper output |
|---|---|---|
| `five_seed_benchmark.py` | Main benchmark. Samples 1,000 train / 400 test records per seed (seeds 42–46), standardizes and one-hot encodes, compresses with PCA or MI to 4/8 features, rescales to [0, π] using train statistics only, then evaluates all five models. Also logs off-diagonal Gram statistics. | Tables I–II, Figs. 1–3 |
| `prepare_data.py` | Builds the seed-42 `.npz` splits used by the noise stress test. | — |
| `run_experiments.py` | NISQ stress test: 4-qubit ZZ-map QSVC on 100 train / 60 test records, ideal statevector vs. noisy Aer density-matrix (512 shots). | Table III, Fig. 4 |
| `kernel_drift.py` | Frobenius drift and MAE between ideal and noisy training Gram matrices. | Table III |
| `make_figures.py` | Renders all four 600-DPI PNG figures. Imports helpers from `five_seed_benchmark.py`, so keep both files in the same folder. | Figs. 1–4 |

### Outputs (`results/`)

| File | Contents |
|---|---|
| `five_seed_raw.csv` | One row per (seed, qubits, compression, model): Accuracy, Precision, Recall, F1, FPR, AUROC, Recall@FPR≤1%, runtime. The `Seed == 42` rows form the primary split (Table II). |
| `five_seed_summary.csv` | Mean ± std across the five seeds (Table I). |
| `five_seed_kernel_stats.csv` | Off-diagonal Gram mean and variance for both feature maps, per seed (Fig. 2). |
| `experiment_metrics.csv` | Noise stress-test metrics (Table III, Fig. 4). |
| `kernel_noise_drift.csv` | Gram drift metrics (Table III). |
| `fig1`–`fig4` `.png` | Paper figures. |

NSL-KDD (`KDDTrain+.txt`, `KDDTest+.txt`) is downloaded into `data/` automatically on first run.

## Quickstart

Tested with Python 3.10+.

```bash
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install numpy pandas scikit-learn xgboost qiskit qiskit-aer qiskit-machine-learning matplotlib

python five_seed_benchmark.py   # ~1–2 min: Tables I–II, kernel stats
python prepare_data.py          # seed-42 splits for the noise test
python run_experiments.py       # ~25 min: noisy density-matrix simulation dominates
python kernel_drift.py          # Gram drift metrics
python make_figures.py          # all four figures
```

For a quick check, run a single seed with `python five_seed_benchmark.py --seeds 42`.

## Reproducibility Notes

- All sampling, model, and MI seeds are fixed. Across machines, accuracy, F1, and Recall@FPR≤1% reproduce exactly. A few QSVC AUROC values can differ in the last decimals because of floating-point tie-breaking.
- Runtimes depend on hardware and are reported only for relative comparison.
- The noise subset uses min-max (rather than z-score) scaling before compression. Ideal and noisy runs share identical inputs, so their comparison is unaffected.
- All models use default hyperparameters; no tuning was performed.

## Citation

```bibtex
@misc{patil_2026_25042001,
  author       = {Patil, Aryan Sanjay},
  title        = {{Classical Machine Learning vs. Quantum Kernel Classifiers for Network Intrusion Detection: Kernel Geometry, Threshold Calibration, and NISQ Noise Sensitivity}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25042001},
  url          = {https://doi.org/10.5281/zenodo.25042001}
}
```
