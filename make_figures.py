from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score

DATA = Path("data")
RESULTS = Path("results")
DOUBLE_COL = 7.16
SHOTS_NOTE = "512 shots"
FPR_ZONE = 1.0

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.4,
    "grid.color": "#D0D0D0",
    "hatch.linewidth": 0.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

EDGE = "#222222"
HATCH = "////"
MODELS = {
    "Classical_SVM_RBF":            ("SVM (RBF)",     "#3B6998", False),
    "Random_Forest":                ("Random Forest", "#2A9D8F", False),
    "XGBoost":                      ("XGBoost",       "#E76F51", False),
    "QSVC_ZFeatureMap_Unentangled": ("QSVC (Z-Map)",  "#7B5EA7", True),
    "QSVC_ZZFeatureMap_Entangled":  ("QSVC (ZZ-Map)", "#C83E6B", True),
}
ORDER = [v[0] for v in MODELS.values()]
COLOR = {v[0]: v[1] for v in MODELS.values()}
QUANTUM = {v[0] for v in MODELS.values() if v[2]}
COMPRESSIONS = [("PCA", "PCA (linear)"), ("Mutual_Info", "Mutual information (non-linear)")]


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=600)
    plt.close(fig)


def draw_bars(ax, x, h, w, color, hatched=False, **kw):
    return ax.bar(x, h, w, color=color, edgecolor=EDGE, linewidth=0.5,
                  hatch=HATCH if hatched else None, **kw)


def value_labels(ax, container, texts=None, bold=None, size=6):
    for i, b in enumerate(container):
        h = b.get_height()
        ax.annotate(texts[i] if texts else f"{h:.1f}",
                    (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, linespacing=1.1,
                    fontweight="bold" if bold is not None and bold[i] else "normal")


def fig1_f1(ideal):
    qubits = sorted(ideal["Qubits"].unique())
    x = np.arange(len(qubits))
    bw, gap = 0.15, 0.06
    n_cls = sum(m not in QUANTUM for m in ORDER)
    idx = np.arange(len(ORDER))
    offs = idx * bw + np.where(idx >= n_cls, gap, 0.0)
    offs -= offs.mean()

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.7), sharey=True, layout="constrained")
    for k, (ax, (comp, label)) in enumerate(zip(axes, COMPRESSIONS)):
        sub = ideal[ideal["Compression"] == comp]
        vals = np.array([[float(sub[(sub["ShortModel"] == m) & (sub["Qubits"] == q)]["F1_Score"].iloc[0])
                          for q in qubits] for m in ORDER])
        is_best = np.isclose(vals, vals.max(axis=0))
        for i, m in enumerate(ORDER):
            cont = draw_bars(ax, x + offs[i], vals[i], bw, COLOR[m], m in QUANTUM, label=m)
            value_labels(ax, cont, bold=is_best[i])
        ax.set_title(f"({'ab'[k]}) {label}")
        ax.set_xticks(x, [f"{q} qubits ({q}-D features)" for q in qubits])
        ax.grid(axis="y")

    top = np.ceil((ideal["F1_Score"].max() + 6) / 5) * 5
    axes[0].set_ylim(0, top)
    axes[0].set_ylabel("F1-score (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(ORDER))
    save(fig, "fig1_f1_comparison")


def fig2_concentration(kdf):
    ksum = kdf.groupby(["Qubits", "Compression"], sort=False).agg(
        ZZ_Mean=("ZZ_Mean", "mean"), ZZ_Mean_std=("ZZ_Mean", "std"),
        ZZ_Var=("ZZ_Var", "mean"), ZZ_Var_std=("ZZ_Var", "std"),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.55), layout="constrained")
    x = np.arange(2)
    w = 0.30
    for i, (comp, lbl, col) in enumerate([("PCA", "PCA (Linear)", "#3B6998"), ("Mutual_Info", "Mutual Info (Non-linear)", "#2A9D8F")]):
        sub = ksum[ksum["Compression"] == comp].sort_values("Qubits")
        b1 = ax1.bar(x + (i - 0.5) * w, sub["ZZ_Var"], w, yerr=sub["ZZ_Var_std"], capsize=2.5,
                     color=col, edgecolor=EDGE, lw=0.5, error_kw=dict(lw=0.6), label=lbl)
        for bar, v, s in zip(b1, sub["ZZ_Var"], sub["ZZ_Var_std"]):
            ax1.annotate(f"{v:.4f}", (bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.004),
                         ha="center", va="bottom", fontsize=6)
        b2 = ax2.bar(x + (i - 0.5) * w, sub["ZZ_Mean"], w, yerr=sub["ZZ_Mean_std"], capsize=2.5,
                     color=col, edgecolor=EDGE, lw=0.5, error_kw=dict(lw=0.6), label=lbl)
        for bar, v, s in zip(b2, sub["ZZ_Mean"], sub["ZZ_Mean_std"]):
            ax2.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height() + s + 0.015),
                         ha="center", va="bottom", fontsize=6)

    ax1.set_xticks(x, ["4 Qubits", "8 Qubits"])
    ax1.set_ylim(0, 0.215)
    ax1.set_ylabel("Off-diagonal variance $\\mathrm{Var}_{i \\neq j}[K_{ij}]$")
    ax1.set_title("(a) ZZ-Map Gram matrix variance (5 seeds)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=6.5)

    ax2.set_xticks(x, ["4 Qubits", "8 Qubits"])
    ax2.set_ylim(0, 0.78)
    ax2.set_ylabel("Off-diagonal mean $\\mathbb{E}_{i \\neq j}[K_{ij}]$")
    ax2.set_title("(b) ZZ-Map off-diagonal kernel mean (5 seeds)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=6.5)
    save(fig, "fig2_kernel_concentration")


def z_kernel_matrix(X1, X2, reps=2):
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    def st(X):
        s = np.zeros((X.shape[0], X.shape[1], 2), dtype=np.complex128)
        s[:, :, 0] = 1.0
        ph = np.exp(1j * 2.0 * X)
        for _ in range(reps):
            s = np.einsum("ab,ndb->nda", H, s)
            s[:, :, 1] *= ph
        return s
    S1, S2 = st(X1), st(X2)
    return np.abs(np.prod(np.einsum("iqb,jqb->ijq", S1.conj(), S2), axis=-1)) ** 2


def zz_kernel_matrix(X1, X2, reps=2):
    def st(X):
        N, d = X.shape
        dim = 1 << d
        bits = ((np.arange(dim)[:, None]) >> np.arange(d)[None, :]) & 1
        pairs = [(i, i + 1) for i in range(d - 1)]
        pair_xor = np.stack([bits[:, i] ^ bits[:, j] for i, j in pairs], axis=1)
        phase_1q = 2.0 * (X @ bits.T)
        pmx = np.pi - X
        phase_2q = np.stack([2.0 * pmx[:, i] * pmx[:, j] for i, j in pairs], axis=1) @ pair_xor.T
        diag = np.exp(1j * (phase_1q + phase_2q))
        psi = np.zeros((N, dim), dtype=np.complex128)
        psi[:, 0] = 1.0
        for _ in range(reps):
            psi = psi.reshape((N,) + (2,) * d)
            for ax in range(1, d + 1):
                psi = np.moveaxis(psi, ax, -1)
                a, b = psi[..., 0] + psi[..., 1], psi[..., 0] - psi[..., 1]
                psi = np.stack([a, b], axis=-1) / np.sqrt(2.0)
                psi = np.moveaxis(psi, -1, ax)
            psi = psi.reshape((N, dim)) * diag
        return psi
    S1, S2 = st(X1), st(X2)
    return np.abs(S1.conj() @ S2.T) ** 2


def fig3_roc_pareto(ideal):
    d8 = np.load(DATA / "nslkdd_8q.npz")
    X_tr, X_te, y_tr, y_te = d8["X_tr_mi"], d8["X_te_mi"], d8["y_train"], d8["y_test"]
    svm8 = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42).fit(X_tr, y_tr)
    rf8 = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
    Kz_tr, Kz_te = z_kernel_matrix(X_tr, X_tr), z_kernel_matrix(X_te, X_tr)
    qz8 = SVC(kernel="precomputed", C=1.0).fit(Kz_tr, y_tr)
    Kzz_tr, Kzz_te = zz_kernel_matrix(X_tr, X_tr), zz_kernel_matrix(X_te, X_tr)
    qzz8 = SVC(kernel="precomputed", C=1.0).fit(Kzz_tr, y_tr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.0), layout="constrained")
    mi_df = ideal[ideal["Compression"] == "Mutual_Info"].copy()
    pts = mi_df.sort_values(["FPR", "Accuracy"], ascending=[True, False])
    pareto, best_acc = [], -1.0
    for _, row in pts.iterrows():
        if row["Accuracy"] > best_acc:
            pareto.append(row)
            best_acc = row["Accuracy"]
    pareto_df = pd.DataFrame(pareto)

    ax1.axvspan(-0.25, FPR_ZONE, color=COLOR["QSVC (Z-Map)"], alpha=0.08, lw=0)
    ax1.text(0.03, 0.94, f"Default FPR $\\leq$ {FPR_ZONE:g}%", transform=ax1.get_xaxis_transform(),
             fontsize=6.3, style="italic", color="#5A3E85")
    ax1.plot(pareto_df["FPR"], pareto_df["Accuracy"], ls="--", lw=1.0, color="#444444", zorder=2)

    markers = {4: "o", 8: "s"}
    for _, r in mi_df.iterrows():
        ax1.scatter(r["FPR"], r["Accuracy"], s=34, marker=markers[int(r["Qubits"])],
                    color=COLOR[r["ShortModel"]], edgecolor=EDGE, lw=0.5, zorder=3)

    annots = {
        ("QSVC (ZZ-Map)", 4): (36, -12),
        ("QSVC (Z-Map)", 8): (-4, 15),
        ("Random Forest", 4): (-14, 11),
        ("Random Forest", 8): (-16, 10),
    }
    for _, r in mi_df.iterrows():
        key = (r["ShortModel"], int(r["Qubits"]))
        if key in annots:
            dx, dy = annots[key]
            ax1.annotate(f"{r['ShortModel']} ({int(r['Qubits'])}Q)", (r["FPR"], r["Accuracy"]),
                         xytext=(dx, dy), textcoords="offset points", fontsize=5.8, ha="center",
                         arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555", shrinkA=0, shrinkB=3.5))

    ax1.set_xlim(-0.25, 5.0)
    ax1.set_ylim(64.5, 87.5)
    ax1.set_xlabel("Default-threshold FPR (%)  ← better")
    ax1.set_ylabel("Accuracy (%)  → better")
    ax1.set_title("(a) Default operating points (MI features)")
    ax1.grid(True)

    leg_handles = [
        Line2D([], [], ls="", marker="o", ms=4.5, mfc=COLOR[m], mec=EDGE, mew=0.4, label=m)
        for m in ["Random Forest", "XGBoost", "SVM (RBF)", "QSVC (Z-Map)", "QSVC (ZZ-Map)"]
    ] + [
        Line2D([], [], ls="", marker="o", ms=4.5, mfc="#BBBBBB", mec=EDGE, mew=0.4, label="4 qubits"),
        Line2D([], [], ls="", marker="s", ms=4.5, mfc="#BBBBBB", mec=EDGE, mew=0.4, label="8 qubits"),
        Line2D([], [], ls="--", lw=1.0, color="#444444", label="Pareto front"),
    ]
    ax1.legend(handles=leg_handles, loc="lower right", ncol=2, fontsize=5.5,
               handletextpad=0.3, columnspacing=0.6, labelspacing=0.25)

    roc_models = [
        ("Random Forest", rf8.predict_proba(X_te)[:, 1], "-"),
        ("SVM (RBF)", svm8.decision_function(X_te), "-"),
        ("QSVC (ZZ-Map)", qzz8.decision_function(Kzz_te), "--"),
        ("QSVC (Z-Map)", qz8.decision_function(Kz_te), "--"),
    ]
    ax2.axvline(1.0, color="#5A3E85", ls=":", lw=0.9)
    ax2.text(1.25, 18, "FPR = 1% cutoff", fontsize=6.3, color="#5A3E85", style="italic")
    for name, scores, ls in roc_models:
        fprs, tprs, _ = roc_curve(y_te, scores)
        auc = roc_auc_score(y_te, scores) * 100
        ax2.plot(fprs * 100, tprs * 100, ls=ls, lw=1.2, color=COLOR[name], label=f"{name} (AUC {auc:.1f}%)")

    ax2.set_xlim(0, 15)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("False positive rate (%)")
    ax2.set_ylabel("Attack recall / TPR (%)")
    ax2.set_title("(b) Threshold-swept ROC (8Q MI, low-FPR zoom)")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=6.1)
    save(fig, "fig3_roc_and_pareto")


def fig4_noise(noise):
    pairs = {}
    for comp, _ in COMPRESSIONS:
        g = noise[noise["Compression"] == comp].sort_values("Runtime_sec")
        pairs[comp] = (g.iloc[0], g.iloc[1])

    comps = [c for c, _ in COMPRESSIONS]
    x = np.arange(len(comps))
    metric_color = {"Accuracy": "#3B6998", "F1_Score": "#C83E6B"}
    runtime_color = "#9AA5B1"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.7), layout="constrained")
    w = 0.19
    specs = [("Accuracy", 0), ("Accuracy", 1), ("F1_Score", 0), ("F1_Score", 1)]
    for k, (metric, noisy) in enumerate(specs):
        vals = [pairs[c][noisy][metric] for c in comps]
        cont = draw_bars(ax1, x + (k - 1.5) * w, vals, w, metric_color[metric], hatched=noisy)
        value_labels(ax1, cont, size=5.5)

    drop = max(pairs[c][0][m] - pairs[c][1][m] for c in comps for m in metric_color)
    ax1.text(0.98, 0.97, f"Max drop under noise: {drop:.2f} pp\n{SHOTS_NOTE}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=6.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F3EEF9", ec="#7B5EA7", lw=0.6))
    ymax = max(pairs[c][i][m] for c in comps for i in (0, 1) for m in metric_color)
    ax1.set_ylim(0, np.ceil((ymax + 30) / 5) * 5)
    ax1.set_yticks(np.arange(0, min(100, ymax + 10) + 1, 20))
    ax1.set_xticks(x, [lbl for _, lbl in COMPRESSIONS])
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Classification stability under NISQ noise")
    ax1.grid(axis="y")

    w = 0.32
    rts = {c: (pairs[c][0]["Runtime_sec"], pairs[c][1]["Runtime_sec"]) for c in comps}
    for k in (0, 1):
        vals = [rts[c][k] for c in comps]
        texts = [f"{v:.1f} s" if k == 0 else f"{v:.1f} s\n({v / rts[c][0]:.0f}× slower)"
                 for c, v in zip(comps, vals)]
        cont = draw_bars(ax2, x + (k - 0.5) * w, vals, w, runtime_color, hatched=k)
        value_labels(ax2, cont, texts=texts, size=6)

    all_rt = [v for pair in rts.values() for v in pair]
    ax2.set_yscale("log")
    ax2.set_ylim(min(all_rt) * 0.3, max(all_rt) * 12)
    ax2.set_xticks(x, [lbl for _, lbl in COMPRESSIONS])
    ax2.set_ylabel("Runtime (s, log scale)")
    ax2.set_title("(b) Simulation runtime cost")
    ax2.grid(axis="y", which="major")

    handles = [
        Patch(fc=metric_color["Accuracy"], ec=EDGE, lw=0.5, label="Accuracy"),
        Patch(fc=metric_color["F1_Score"], ec=EDGE, lw=0.5, label="F1-score"),
        Patch(fc=runtime_color, ec=EDGE, lw=0.5, label="Runtime"),
        Patch(fc="white", ec=EDGE, lw=0.5, label="Ideal simulator"),
        Patch(fc="white", ec=EDGE, lw=0.5, hatch=HATCH, label="Noisy Aer (density matrix)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5)
    save(fig, "fig4_nisq_noise_resilience")


def main():
    df = pd.read_csv(RESULTS / "experiment_metrics.csv")
    df["ShortModel"] = df["Model"].map({k: v[0] for k, v in MODELS.items()})
    ideal = df[df["Experiment"] == "Ideal_Benchmark"]
    noise = df[df["Experiment"] == "Noise_Stress_Test"]
    kdf = pd.read_csv(RESULTS / "five_seed_kernel_stats.csv")

    fig1_f1(ideal)
    fig2_concentration(kdf)
    fig3_roc_pareto(ideal)
    fig4_noise(noise)
    print(f"Saved all 4 600-DPI PNG figures to {RESULTS}/")


if __name__ == "__main__":
    main()