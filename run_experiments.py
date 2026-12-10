import os
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from qiskit.circuit.library import z_feature_map, zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)


def evaluate_predictions(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        "F1_Score": round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        "FPR": round(fpr * 100, 2),
    }


def compute_exact_quantum_kernels(feature_map, X_train, X_test):
    """Computes exact statevector fidelity kernels |<psi(x)|psi(y)>|^2 in O(N) circuit evaluations."""
    params = list(feature_map.parameters)

    def get_states(X):
        states = np.empty((len(X), 2 ** feature_map.num_qubits), dtype=np.complex128)
        for i, row in enumerate(X):
            bound = feature_map.assign_parameters(dict(zip(params, row)))
            states[i] = Statevector.from_instruction(bound).data
        return states

    S_tr = get_states(X_train)
    S_te = get_states(X_test)
    K_train = np.abs(S_tr @ S_tr.conj().T) ** 2
    K_test = np.abs(S_te @ S_tr.conj().T) ** 2
    return K_train, K_test


def build_nisq_noise_model():
    noise_model = NoiseModel()
    err_1q = depolarizing_error(0.001, 1)
    err_2q = depolarizing_error(0.01, 2)
    ro_err = ReadoutError([[0.98, 0.02], [0.02, 0.98]])
    noise_model.add_all_qubit_quantum_error(err_1q, ["rz", "sx", "x", "h", "p", "u1", "u2", "u3"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cx", "cz"])
    noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


records = []

# =====================================================================
# PART A: Ideal Statevector Benchmark (Superseded by five_seed_benchmark.py)
# =====================================================================
# for n_qubits in [4, 8]:
#     data = np.load(f"data/nslkdd_{n_qubits}q.npz")
#     y_train, y_test = data["y_train"], data["y_test"]
#
#     for feat_method, X_tr, X_te in [
#         ("PCA", data["X_tr_pca"], data["X_te_pca"]),
#         ("Mutual_Info", data["X_tr_mi"], data["X_te_mi"]),
#     ]:
#         print(f"\n=== Running {n_qubits} Qubits | Feature Compression: {feat_method} ===")
#
#         # 1. Classical Baselines
#         classical_models = {
#             "Classical_SVM_RBF": SVC(kernel="rbf", C=1.0, random_state=42),
#             "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=42),
#             "XGBoost": XGBClassifier(n_estimators=100, eval_metric="logloss", random_state=42),
#         }
#
#         for name, clf in classical_models.items():
#             t0 = time.perf_counter()
#             clf.fit(X_tr, y_train)
#             preds = clf.predict(X_te)
#             elapsed = round(time.perf_counter() - t0, 3)
#
#             metrics = evaluate_predictions(y_test, preds)
#             records.append({
#                 "Experiment": "Ideal_Benchmark", "Qubits": n_qubits,
#                 "Compression": feat_method, "Model": name,
#                 "Backend": "Classical_CPU", **metrics, "Runtime_sec": elapsed,
#             })
#             print(f"  {name:28s} -> Acc: {metrics['Accuracy']:5.2f}% | F1: {metrics['F1_Score']:5.2f}% | FPR: {metrics['FPR']:5.2f}% | {elapsed}s")
#
#         # 2. Quantum Models: Unentangled (ZFeatureMap) vs Entangled (ZZFeatureMap)
#         q_maps = {
#             "QSVC_ZFeatureMap_Unentangled": z_feature_map(feature_dimension=n_qubits, reps=2),
#             "QSVC_ZZFeatureMap_Entangled": zz_feature_map(feature_dimension=n_qubits, reps=2, entanglement="linear"),
#         }
#
#         for qname, fmap in q_maps.items():
#             t0 = time.perf_counter()
#             K_tr, K_te = compute_exact_quantum_kernels(fmap, X_tr, X_te)
#             qsvc = SVC(kernel="precomputed", C=1.0)
#             qsvc.fit(K_tr, y_train)
#             preds = qsvc.predict(K_te)
#             elapsed = round(time.perf_counter() - t0, 3)
#
#             metrics = evaluate_predictions(y_test, preds)
#             records.append({
#                 "Experiment": "Ideal_Benchmark", "Qubits": n_qubits,
#                 "Compression": feat_method, "Model": qname,
#                 "Backend": "Ideal_Statevector", **metrics, "Runtime_sec": elapsed,
#             })
#             print(f"  {qname:28s} -> Acc: {metrics['Accuracy']:5.2f}% | F1: {metrics['F1_Score']:5.2f}% | FPR: {metrics['FPR']:5.2f}% | {elapsed}s")

# =====================================================================
# PART B: NISQ Noisy Hardware Stress-Test (4 Qubits, 100 Train / 60 Test)
# =====================================================================
print("\n=== Running Part B: NISQ Hardware Noise Stress-Test (4 Qubits) ===")
data4 = np.load("data/nslkdd_4q.npz")
tr_idx = np.concatenate([np.where(data4["y_train"] == 0)[0][:50], np.where(data4["y_train"] == 1)[0][:50]])
te_idx = np.concatenate([np.where(data4["y_test"] == 0)[0][:30], np.where(data4["y_test"] == 1)[0][:30]])

noise_model = build_nisq_noise_model()
noisy_backend = AerSimulator(method="density_matrix", noise_model=noise_model)
noisy_sampler = AerSampler.from_backend(noisy_backend, default_shots=512)
noisy_fidelity = ComputeUncompute(sampler=noisy_sampler)

fmap_4q = zz_feature_map(feature_dimension=4, reps=2, entanglement="linear")

for feat_method, X_tr_full, X_te_full in [
    ("PCA", data4["X_tr_pca"], data4["X_te_pca"]),
    ("Mutual_Info", data4["X_tr_mi"], data4["X_te_mi"]),
]:
    X_tr_s, y_tr_s = X_tr_full[tr_idx], data4["y_train"][tr_idx]
    X_te_s, y_te_s = X_te_full[te_idx], data4["y_test"][te_idx]

    # Ideal exact baseline on same subset
    t0 = time.perf_counter()
    K_tr_id, K_te_id = compute_exact_quantum_kernels(fmap_4q, X_tr_s, X_te_s)
    clf_id = SVC(kernel="precomputed", C=1.0).fit(K_tr_id, y_tr_s)
    preds_id = clf_id.predict(K_te_id)
    el_id = round(time.perf_counter() - t0, 3)
    m_id = evaluate_predictions(y_te_s, preds_id)
    records.append({
        "Experiment": "Noise_Stress_Test", "Qubits": 4, "Compression": feat_method,
        "Model": "QSVC_ZZFeatureMap_Entangled", "Backend": "Ideal_Statevector_Sub",
        **m_id, "Runtime_sec": el_id,
    })
    print(f"  [{feat_method:11s} | Ideal_Statevector_Sub   ] -> Acc: {m_id['Accuracy']:5.2f}% | F1: {m_id['F1_Score']:5.2f}% | FPR: {m_id['FPR']:5.2f}% | {el_id}s")

    # Noisy Qiskit Aer shot-based simulation
    t0 = time.perf_counter()
    qk_noisy = FidelityQuantumKernel(fidelity=noisy_fidelity, feature_map=fmap_4q)
    clf_noisy = QSVC(quantum_kernel=qk_noisy, C=1.0).fit(X_tr_s, y_tr_s)
    preds_noisy = clf_noisy.predict(X_te_s)
    el_noisy = round(time.perf_counter() - t0, 3)
    m_noisy = evaluate_predictions(y_te_s, preds_noisy)
    records.append({
        "Experiment": "Noise_Stress_Test", "Qubits": 4, "Compression": feat_method,
        "Model": "QSVC_ZZFeatureMap_Entangled", "Backend": "NISQ_Noisy_Aer_512shots",
        **m_noisy, "Runtime_sec": el_noisy,
    })
    print(f"  [{feat_method:11s} | NISQ_Noisy_Aer_512shots ] -> Acc: {m_noisy['Accuracy']:5.2f}% | F1: {m_noisy['F1_Score']:5.2f}% | FPR: {m_noisy['FPR']:5.2f}% | {el_noisy}s")

df_results = pd.DataFrame(records)
df_results.to_csv("results/experiment_metrics.csv", index=False)
print("\nAll experiments finished! Saved full metrics to results/experiment_metrics.csv")