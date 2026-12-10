"""
five_seed_benchmark.py - multi-seed ideal benchmark (classical vs QSVC) on NSL-KDD.

Produces in results/:
  five_seed_raw.csv            one row per (seed, qubits, compression, model): Acc, Prec, Rec,
                               F1, FPR, AUROC, Recall@FPR<=1%, runtime
  five_seed_summary.csv        mean +- std across seeds                      -> Table I
  five_seed_kernel_stats.csv   off-diagonal Gram mean/var per seed (Z & ZZ) -> Fig. 2
The Seed == 42 rows of five_seed_raw.csv are the primary split               -> Table II

Pipeline (matches the paper's Methodology section):
  stratified sample -> StandardScaler (numeric) + one-hot (categorical), fit on TRAIN
  -> PCA or MI top-k, fit on TRAIN -> MinMax to [0, pi] fit on TRAIN, test clipped.

Usage:  python five_seed_benchmark.py            (all seeds)
        python five_seed_benchmark.py --seeds 42 (quick check)
"""
import argparse
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from qiskit.circuit.library import z_feature_map, zz_feature_map
from qiskit.quantum_info import Statevector

DATA, RESULTS = Path("data"), Path("results")
BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
QUBITS = [4, 8]
METHODS = ["PCA", "Mutual_Info"]
N_TRAIN_PER_CLASS, N_TEST_PER_CLASS = 500, 200
FPR_CAP = 0.01
CAT = ["protocol_type", "service", "flag"]
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]


# ------------------------------------------------------------------ data
def load_raw():
    DATA.mkdir(exist_ok=True)
    out = []
    for f in ("KDDTrain+.txt", "KDDTest+.txt"):
        path = DATA / f
        if not path.exists():
            urllib.request.urlretrieve(BASE_URL + f, path)
        df = pd.read_csv(path, names=COLUMNS).drop(columns=["difficulty"])
        df["target"] = (df["label"] != "normal").astype(int)
        out.append(df)
    return out


def stratified_sample(df, n_per_class, seed):
    parts = [g.sample(n=n_per_class, random_state=seed) for _, g in df.groupby("target")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def encode(train, test):
    Xtr, Xte = train.drop(columns=["label", "target"]), test.drop(columns=["label", "target"])
    num = [c for c in Xtr.columns if c not in CAT]
    ct = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])
    return ct.fit_transform(Xtr), ct.transform(Xte)


def compress(Xtr, Xte, ytr, k, method, seed):
    if method == "PCA":
        red = PCA(n_components=k, random_state=seed).fit(Xtr)
    else:
        red = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=seed), k=k).fit(Xtr, ytr)
    Ztr, Zte = red.transform(Xtr), red.transform(Xte)
    scaler = MinMaxScaler((0, np.pi)).fit(Ztr)          # fit on TRAIN only
    return scaler.transform(Ztr), np.clip(scaler.transform(Zte), 0, np.pi)


# ------------------------------------------------------------------ metrics / kernels
def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fprs, tprs, _ = roc_curve(y, score)
    return {
        "Accuracy": accuracy_score(y, pred) * 100,
        "Precision": precision_score(y, pred, zero_division=0) * 100,
        "Recall": recall_score(y, pred, zero_division=0) * 100,
        "F1_Score": f1_score(y, pred, zero_division=0) * 100,
        "FPR": fp / (fp + tn) * 100,
        "AUROC": roc_auc_score(y, score) * 100,
        "Recall_at_FPR1": tprs[fprs <= FPR_CAP].max() * 100,
    }


def states(fmap, X):
    return np.array([Statevector(fmap.assign_parameters(row)).data for row in X])


def fidelity_kernels(fmap, Xtr, Xte):
    Str, Ste = states(fmap, Xtr), states(fmap, Xte)
    return np.abs(Str @ Str.conj().T) ** 2, np.abs(Ste @ Str.conj().T) ** 2


def offdiag_stats(K):
    v = K[~np.eye(len(K), dtype=bool)]
    return float(v.mean()), float(v.var())


# ------------------------------------------------------------------ main loop
def run_seed(seed, train_df, test_df):
    tr = stratified_sample(train_df, N_TRAIN_PER_CLASS, seed)
    te = stratified_sample(test_df, N_TEST_PER_CLASS, seed)
    ytr, yte = tr["target"].to_numpy(), te["target"].to_numpy()
    Etr, Ete = encode(tr, te)
    rows, kstats = [], []

    for k in QUBITS:
        for method in METHODS:
            Xtr, Xte = compress(Etr, Ete, ytr, k, method, seed)
            base = {"Seed": seed, "Qubits": k, "Compression": method}

            classical = {
                "Classical_SVM_RBF": SVC(kernel="rbf", C=1.0, random_state=seed),
                "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=seed),
                "XGBoost": XGBClassifier(n_estimators=100, eval_metric="logloss", random_state=seed),
            }
            for name, clf in classical.items():
                t0 = time.perf_counter()
                clf.fit(Xtr, ytr)
                pred = clf.predict(Xte)
                score = clf.decision_function(Xte) if isinstance(clf, SVC) else clf.predict_proba(Xte)[:, 1]
                rt = time.perf_counter() - t0
                rows.append({**base, "Model": name, **metrics(yte, pred, score), "Runtime_sec": rt})

            ks = dict(base)
            for name, tag, fmap in [
                ("QSVC_ZFeatureMap_Unentangled", "Z", z_feature_map(k, reps=2)),
                ("QSVC_ZZFeatureMap_Entangled", "ZZ", zz_feature_map(k, reps=2, entanglement="linear")),
            ]:
                t0 = time.perf_counter()
                Ktr, Kte = fidelity_kernels(fmap, Xtr, Xte)
                clf = SVC(kernel="precomputed", C=1.0).fit(Ktr, ytr)
                pred, score = clf.predict(Kte), clf.decision_function(Kte)
                rt = time.perf_counter() - t0
                rows.append({**base, "Model": name, **metrics(yte, pred, score), "Runtime_sec": rt})
                ks[f"{tag}_Mean"], ks[f"{tag}_Var"] = offdiag_stats(Ktr)
            kstats.append(ks)
            print(f"seed {seed} | {k}Q {method:11s} done")
    return rows, kstats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    seeds = ap.parse_args().seeds
    RESULTS.mkdir(exist_ok=True)
    train_df, test_df = load_raw()

    all_rows, all_k = [], []
    for s in seeds:
        r, k = run_seed(s, train_df, test_df)
        all_rows += r
        all_k += k
        pd.DataFrame(all_rows).round(4).to_csv(RESULTS / "five_seed_raw.csv", index=False)
        pd.DataFrame(all_k).round(6).to_csv(RESULTS / "five_seed_kernel_stats.csv", index=False)

    raw = pd.DataFrame(all_rows)
    cols = ["Accuracy", "F1_Score", "AUROC", "Recall_at_FPR1"]
    summ = raw.groupby(["Qubits", "Compression", "Model"], sort=False)[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.round(2).to_csv(RESULTS / "five_seed_summary.csv")
    print(summ.round(2).to_string())


if __name__ == "__main__":
    main()