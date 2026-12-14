"""Predict blood-brain barrier permeability (BBBP) from SMILES strings.

Compares three models (logistic regression, random forest, histogram gradient boosting)
across three feature sets (physicochemical descriptors, Morgan fingerprints, both),
under two validation splits (Bemis-Murcko scaffold split and stratified random split).

Usage:
    ./get_data.sh                 # downloads data/BBBP.csv
    python train.py               # writes figures and metrics to output/
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")          # RDKit prints a warning per unparseable SMILES
SEED = 42
TEST_FRAC = 0.2
ROOT = Path(__file__).parent
DATA, OUT = ROOT / "data" / "BBBP.csv", ROOT / "output"
OUT.mkdir(exist_ok=True)

DESCRIPTORS = {                          # the six physicochemical descriptors
    "MolWt": Descriptors.MolWt,                      # molecular weight
    "MolLogP": Descriptors.MolLogP,                  # lipophilicity
    "TPSA": Descriptors.TPSA,                        # topological polar surface area
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
}
DESC_NAMES = list(DESCRIPTORS)

log_lines = []


def log(msg):
    """Print to the console and keep the line for output/run_log.txt."""
    print(msg)
    log_lines.append(str(msg))


# ----------------------------------------------------------------------------
# 1. Load and clean: parse every SMILES, drop the ones RDKit cannot read
# ----------------------------------------------------------------------------
def load_clean():
    raw = pd.read_csv(DATA)
    log(f"Loaded {len(raw)} rows from {DATA.name}")

    mols, keep = [], []
    for i, smi in enumerate(raw.smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None and mol.GetNumAtoms() > 0:
            mols.append(mol)
            keep.append(i)

    df = raw.iloc[keep].reset_index(drop=True)
    df["mol"] = mols
    n_bad = len(raw) - len(df)
    pos = int(df.p_np.sum())
    log(f"Dropped {n_bad} unparseable SMILES; {len(df)} valid compounds remain")
    log(f"Class balance: {pos} permeable ({pos / len(df):.1%}), "
        f"{len(df) - pos} non-permeable ({1 - pos / len(df):.1%})")
    return df, {"rows_in_file": len(raw), "invalid_smiles": n_bad, "valid_compounds": len(df),
                "n_permeable": pos, "n_non_permeable": len(df) - pos,
                "percent_permeable": round(100 * pos / len(df), 1)}


# ----------------------------------------------------------------------------
# 2. Featurise: 6 descriptors, and 2048-bit radius-2 Morgan fingerprints
# ----------------------------------------------------------------------------
def featurise(mols):
    desc = np.array([[f(m) for f in DESCRIPTORS.values()] for m in mols], dtype=float)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = np.array([gen.GetFingerprintAsNumPy(m) for m in mols], dtype=np.uint8)
    log(f"Features: descriptors {desc.shape}, Morgan fingerprints {fp.shape}")
    return desc, fp


# ----------------------------------------------------------------------------
# 3. Splits
# ----------------------------------------------------------------------------
def scaffold_groups(mols):
    """Map each Bemis-Murcko scaffold to the indices of the molecules that share it."""
    groups = {}
    for i, mol in enumerate(mols):
        try:
            scaffold = MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            scaffold = ""                       # unparseable scaffold: its own bucket
        groups.setdefault(scaffold, []).append(i)
    return groups


def _fill(ordered, n_total, test_frac):
    """Walk scaffold groups in order, filling train until it is full; rest is test."""
    n_train = int(np.floor((1 - test_frac) * n_total))
    train, test = [], []
    for idx in ordered:
        (train if len(train) + len(idx) <= n_train else test).extend(idx)
    return np.array(train), np.array(test)


def scaffold_split(groups, n_total, test_frac=TEST_FRAC):
    """Deterministic Bemis-Murcko scaffold split, as used by DeepChem/MoleculeNet.

    Molecules sharing a core scaffold always land in the same set, so the test set
    contains chemistry the model has never seen. Scaffold groups are ordered by size
    (largest first) and the biggest go to train, which leaves the test set made of
    rare, singleton scaffolds -- deliberately the hardest case. No seed is involved.
    """
    ordered = [v for _, v in sorted(groups.items(),
                                    key=lambda kv: (len(kv[1]), kv[1][0]), reverse=True)]
    return _fill(ordered, n_total, test_frac)


def scaffold_split_shuffled(groups, n_total, seed, test_frac=TEST_FRAC):
    """Scaffold split with the groups shuffled instead of size-ordered.

    Still leak-free (a scaffold never straddles the split), but the test set is a
    representative mix of common and rare scaffolds rather than only rare ones.
    Repeating it over several seeds shows how much the scaffold score moves around.
    """
    vals = list(groups.values())
    np.random.default_rng(seed).shuffle(vals)
    return _fill(vals, n_total, test_frac)


def random_split(y, test_frac=TEST_FRAC):
    """Stratified random split, the optimistic benchmark."""
    train, test = train_test_split(np.arange(len(y)), test_size=test_frac,
                                   random_state=SEED, stratify=y)
    log(f"Random split:   {len(train)} train / {len(test)} test")
    return train, test


# ----------------------------------------------------------------------------
# 4. Models
# ----------------------------------------------------------------------------
def make_models():
    """Fresh, untrained models. class_weight counters the ~76% positive imbalance."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED)),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=SEED),
    }


def evaluate(model, Xtr, ytr, Xte, yte):
    """Fit, then score with ROC-AUC, PR-AUC and F1 at the default 0.5 threshold."""
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    return {"roc_auc": roc_auc_score(yte, prob),
            "pr_auc": average_precision_score(yte, prob),
            "f1": f1_score(yte, (prob >= 0.5).astype(int))}, prob


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
def fig_roc(curves, path):
    """fig1: ROC curves for the three models on the scaffold test set."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, (yte, prob, auc) in curves.items():
        fpr, tpr, _ = roc_curve(yte, prob)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", lw=1, color="grey", label="Chance (AUC = 0.500)")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC on the scaffold test set (descriptors + fingerprints)",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_importance(model, path):
    """fig2: random-forest importance of the six physicochemical descriptors."""
    imp = pd.Series(model.feature_importances_, index=DESC_NAMES).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(imp.index, imp.values, color="#4878a8")
    for name, v in imp.items():
        ax.text(v + 0.005, name, f"{v:.3f}", va="center", fontsize=9)
    ax.set(xlabel="Mean decrease in impurity", xlim=(0, imp.max() * 1.18),
           title="Descriptor importance (random forest, scaffold split)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_molecules(df, test_idx, prob, path):
    """fig3: two confident correct calls and the two most confident mistakes."""
    sub = pd.DataFrame({"idx": test_idx, "y": df.p_np.values[test_idx], "p": prob})
    sub["correct"] = (sub.p >= 0.5).astype(int) == sub.y
    sub["confidence"] = np.abs(sub.p - 0.5)

    right = sub[sub.correct].nlargest(2, "confidence")
    wrong = sub[~sub.correct].nlargest(2, "confidence")
    picked = pd.concat([right, wrong])

    mols, legends = [], []
    for _, r in picked.iterrows():
        row = df.iloc[int(r.idx)]
        label = "permeable" if r.y == 1 else "not permeable"
        tag = "correct" if r.correct else ("false positive" if r.p >= 0.5 else "false negative")
        name = str(row["name"])[:28]
        mols.append(row.mol)
        legends.append(f"{name}\ntrue: {label} | P(permeable) = {r.p:.2f}\n{tag}")

    img = Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(420, 340),
                               legends=legends, returnPNG=False)
    img.save(path, dpi=(200, 200))
    return [{"name": str(df.iloc[int(r.idx)]["name"]), "smiles": df.iloc[int(r.idx)].smiles,
             "true_label": int(r.y), "predicted_probability": round(float(r.p), 3),
             "outcome": "correct" if r.correct else
                        ("false positive" if r.p >= 0.5 else "false negative")}
            for _, r in picked.iterrows()]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    df, clean_stats = load_clean()
    y = df.p_np.values.astype(int)
    desc, fp = featurise(df.mol.tolist())
    feature_sets = {"descriptors": desc, "fingerprints": fp,
                    "combined": np.hstack([desc, fp])}

    groups = scaffold_groups(df.mol.tolist())
    sc_train, sc_test = scaffold_split(groups, len(df))
    rd_train, rd_test = random_split(y)
    log(f"Scaffold split: {len(groups)} unique scaffolds -> "
        f"{len(sc_train)} train / {len(sc_test)} test")
    log(f"Scaffold test set is {y[sc_test].mean():.1%} permeable "
        f"vs {y.mean():.1%} overall")

    splits = {"scaffold": (sc_train, sc_test), "random": (rd_train, rd_test)}
    for s in range(5):                      # robustness: 5 shuffled scaffold splits
        splits[f"scaffold_shuffled_s{s}"] = scaffold_split_shuffled(groups, len(df), s)

    rows, roc_curves, best = [], {}, None
    for split_name, (tr, te) in splits.items():
        for feat_name, X in feature_sets.items():
            for model_name, model in make_models().items():
                m, prob = evaluate(model, X[tr], y[tr], X[te], y[te])
                rows.append({"split": split_name, "features": feat_name,
                             "model": model_name, **{k: round(v, 4) for k, v in m.items()},
                             "n_train": len(tr), "n_test": len(te)})
                if not split_name.startswith("scaffold_shuffled"):
                    log(f"{split_name:9s} {feat_name:13s} {model_name:21s} "
                        f"ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
                        f"F1 {m['f1']:.3f}")

                if split_name == "scaffold" and feat_name == "combined":
                    roc_curves[model_name] = (y[te], prob, m["roc_auc"])
                    if best is None or m["roc_auc"] > best[1]:
                        best = (model_name, m["roc_auc"], prob)

    table = pd.DataFrame(rows).sort_values(["split", "features", "roc_auc"],
                                           ascending=[True, True, False])
    table.to_csv(OUT / "metrics_table.csv", index=False)

    # figures
    fig_roc(roc_curves, OUT / "fig1_roc_curves.png")
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                class_weight="balanced", n_jobs=-1, random_state=SEED)
    rf.fit(desc[sc_train], y[sc_train])
    fig_importance(rf, OUT / "fig2_feature_importance.png")
    examples = fig_molecules(df, sc_test, best[2], OUT / "fig3_molecules.png")
    log(f"Best scaffold-split model: {best[0]} (ROC-AUC {best[1]:.3f}), used for fig3")

    # summary
    sc = table[table.split == "scaffold"]
    rd = table[table.split == "random"]
    shuf = table[table.split.str.startswith("scaffold_shuffled")]
    robustness = (shuf.groupby(["features", "model"]).roc_auc
                  .agg(["mean", "std", "min", "max"]).round(3)
                  .sort_values("mean", ascending=False).reset_index())
    robustness.to_csv(OUT / "scaffold_robustness.csv", index=False)

    results = {
        "dataset": clean_stats | {"unique_murcko_scaffolds": len(groups),
                                  "scaffold_test_percent_permeable":
                                      round(100 * float(y[sc_test].mean()), 1)},
        "config": {"seed": SEED, "test_fraction": TEST_FRAC,
                   "descriptors": DESC_NAMES, "fingerprint": "Morgan radius=2, 2048 bits",
                   "splits": ["scaffold (deterministic)", "random (stratified)",
                              "scaffold_shuffled_s0..s4"]},
        "best_scaffold": sc.iloc[0].to_dict(),
        "best_random": rd.iloc[0].to_dict(),
        "scaffold_vs_random_roc_gap": round(float(rd.roc_auc.max() - sc.roc_auc.max()), 4),
        "scaffold_shuffled_roc_auc": robustness.to_dict(orient="records"),
        "all_runs": rows,
        "fig3_examples": examples,
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=str))

    log(f"\nBest on scaffold split: {sc.iloc[0].model} + {sc.iloc[0].features} "
        f"(ROC-AUC {sc.iloc[0].roc_auc:.3f})")
    log(f"Best on random split:   {rd.iloc[0].model} + {rd.iloc[0].features} "
        f"(ROC-AUC {rd.iloc[0].roc_auc:.3f})")
    log(f"Random-split optimism:  +{results['scaffold_vs_random_roc_gap']:.3f} ROC-AUC")
    top = robustness.iloc[0]
    log(f"Shuffled scaffold splits (5 seeds), best config {top.model} + {top.features}: "
        f"ROC-AUC {top['mean']:.3f} +/- {top['std']:.3f}")
    (OUT / "run_log.txt").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
