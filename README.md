# Classical ML vs. Quantum Kernel Classifiers for Network Intrusion Detection

Benchmark code, preprocessed NSL-KDD arrays, and experimental artifacts for:
> **Classical Machine Learning vs. Quantum Kernel Classifiers for Network Intrusion Detection: Expressivity, Threshold Calibration, and NISQ Noise Resilience**

## Repository Structure
- `prepare_data.py` — One-hot encodes NSL-KDD, applies stratified sampling ($N_{\text{train}}=1{,}000$, $N_{\text{test}}=400$), standardizes features, and generates $[0, \pi]$-scaled PCA and Mutual Information datasets (`data/nslkdd_4q.npz`, `data/nslkdd_8q.npz`).
- `run_experiments.py` — Runs the ideal statevector benchmark (SVM-RBF, Random Forest, XGBoost/GBDT, unentangled $Z$-map QSVC, and linearly entangled $ZZ$-map QSVC) and the 512-shot noisy Qiskit Aer density-matrix stress test.
- `kernel_drift.py` — Computes off-diagonal Gram matrix concentration statistics and Frobenius drift / MAE metrics.
- `make_figures.py` — Generates all four publication-grade 600-DPI figures (`fig1`–`fig4`) in `results/`.
- `data/` — Preprocessed `.npz` feature splits and NSL-KDD source partitions.
- `results/` — Aggregated CSV metrics and rendered 600-DPI figures.

## Quickstart
```bash
python -m venv venv
venv\Scripts\activate
pip install numpy pandas scikit-learn xgboost qiskit qiskit-aer qiskit-machine-learning matplotlib

python prepare_data.py
python run_experiments.py
python kernel_drift.py
python make_figures.py