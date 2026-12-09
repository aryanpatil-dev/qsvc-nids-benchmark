import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector, DensityMatrix
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

# 1. Build identical NISQ noise model
noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ["rz", "sx", "x", "h", "p", "u1", "u2", "u3"])
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx", "cz"])
noise_model.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))

sim_dm = AerSimulator(method="density_matrix", noise_model=noise_model)
fmap_4q = zz_feature_map(feature_dimension=4, reps=2, entanglement="linear")
fmap_t = transpile(fmap_4q, sim_dm)
params = list(fmap_t.parameters)

def exact_train_kernel(fmap, X):
    p = list(fmap.parameters)
    states = np.array([
        Statevector.from_instruction(fmap.assign_parameters(dict(zip(p, row)))).data
        for row in X
    ])
    return np.abs(states @ states.conj().T) ** 2

def noisy_train_kernel_fast(X, shots=512, seed=42):
    rng = np.random.default_rng(seed)
    n = len(X)
    rhos = []
    for row in X:
        qc = fmap_t.assign_parameters(dict(zip(params, row)))
        qc.save_density_matrix()
        res = sim_dm.run(qc).result()
        rhos.append(np.asarray(res.data(0)["density_matrix"]))
    rhos = np.array(rhos)  # (N, 16, 16)

    # Exact noisy fidelity Tr(rho_i @ rho_j) + 512-shot binomial sampling noise
    K_mean = np.real(np.einsum("ija,kja->ik", rhos, rhos.conj()))
    K_mean = np.clip(K_mean, 0.0, 1.0)
    K_noisy = rng.binomial(shots, K_mean) / shots
    np.fill_diagonal(K_noisy, 1.0)
    return K_noisy

data4 = np.load("data/nslkdd_4q.npz")
tr_idx = np.concatenate([np.where(data4["y_train"] == 0)[0][:50], np.where(data4["y_train"] == 1)[0][:50]])

rows = []
for comp, X_full in [("PCA", data4["X_tr_pca"]), ("Mutual_Info", data4["X_tr_mi"])]:
    X_sub = X_full[tr_idx]
    K_ideal = exact_train_kernel(fmap_4q, X_sub)
    K_noisy = noisy_train_kernel_fast(X_sub, shots=512)

    diff = K_ideal - K_noisy
    frob_abs = float(np.linalg.norm(diff, "fro"))
    frob_rel = float(frob_abs / np.linalg.norm(K_ideal, "fro") * 100)
    mean_abs_err = float(np.mean(np.abs(diff)))

    rows.append({
        "Compression": comp,
        "Frobenius_Diff": round(frob_abs, 4),
        "Relative_Frobenius_Drift_Pct": round(frob_rel, 2),
        "Mean_Entry_MAE": round(mean_abs_err, 4),
    })
    print(f"{comp:11s} -> ||K_ideal - K_noisy||_F = {frob_abs:.4f} | Rel. Drift = {frob_rel:.2f}% | MAE = {mean_abs_err:.4f}")

pd.DataFrame(rows).to_csv("results/kernel_noise_drift.csv", index=False)