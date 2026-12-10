import os
import urllib.request
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, SelectKBest

# 1. Official NSL-KDD raw URLs (UNB / mirror)
BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = ["KDDTrain+.txt", "KDDTest+.txt"]

os.makedirs("data", exist_ok=True)
for fname in FILES:
    dest = os.path.join("data", fname)
    if not os.path.exists(dest):
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(BASE_URL + fname, dest)

# 2. Standard 41 NSL-KDD feature names + label + difficulty
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

train_df = pd.read_csv("data/KDDTrain+.txt", names=COLUMNS).drop(columns=["difficulty"])
test_df = pd.read_csv("data/KDDTest+.txt", names=COLUMNS).drop(columns=["difficulty"])

# 3. Binary target: 0 = normal, 1 = attack (captures zero-day attacks in KDDTest+)
train_df["target"] = (train_df["label"] != "normal").astype(int)
test_df["target"] = (test_df["label"] != "normal").astype(int)

# 4. Stratified balanced subsample (fast enough for CPU quantum kernel simulation)
def stratified_sample(df, n_per_class, seed=42):
    parts = [
        g.sample(n=min(len(g), n_per_class), random_state=seed)
        for _, g in df.groupby("target")
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)

train_sub = stratified_sample(train_df, n_per_class=500)  # 1,000 train rows
test_sub = stratified_sample(test_df, n_per_class=200)    # 400 test rows
X_train_raw = train_sub.drop(columns=["label", "target"])
y_train = train_sub["target"].to_numpy()
X_test_raw = test_sub.drop(columns=["label", "target"])
y_test = test_sub["target"].to_numpy()

# 5. One-hot encode categorical columns + scale numeric columns to [0, pi]
cat_cols = ["protocol_type", "service", "flag"]
num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

preprocessor = ColumnTransformer([
    ("num", MinMaxScaler(feature_range=(0, np.pi)), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

X_train_enc = preprocessor.fit_transform(X_train_raw)
X_test_enc = preprocessor.transform(X_test_raw)

# 6. Generate 4-qubit and 8-qubit compressed datasets (PCA vs Mutual Information)
for k in [4, 8]:
        # Linear: PCA
    pca = PCA(n_components=k, random_state=42)
    Z_tr, Z_te = pca.fit_transform(X_train_enc), pca.transform(X_test_enc)
    sc = MinMaxScaler((0, np.pi)).fit(Z_tr)                 # fit on TRAIN only
    X_tr_pca = sc.transform(Z_tr)
    X_te_pca = np.clip(sc.transform(Z_te), 0, np.pi)         # same scaler, clipped

    # Non-Linear: Mutual Information Selection
    mi = SelectKBest(score_func=lambda X, y: mutual_info_classif(X, y, random_state=42), k=k)
    Z_tr, Z_te = mi.fit_transform(X_train_enc, y_train), mi.transform(X_test_enc)
    sc = MinMaxScaler((0, np.pi)).fit(Z_tr)
    X_tr_mi = sc.transform(Z_tr)
    X_te_mi = np.clip(sc.transform(Z_te), 0, np.pi)

    np.savez(
        f"data/nslkdd_{k}q.npz",
        X_tr_pca=X_tr_pca, X_te_pca=X_te_pca,
        X_tr_mi=X_tr_mi, X_te_mi=X_te_mi,
        y_train=y_train, y_test=y_test
    )
    print(f"Saved data/nslkdd_{k}q.npz -> shapes: {X_tr_pca.shape}, {X_te_pca.shape}")