# Predicting blood-brain barrier permeability from molecular structure

**Author:** Nithilan Vinoth Kumar

Can a model tell, from a drug's chemical structure alone, whether it will cross into the brain? This
project trains three classifiers on the MoleculeNet **BBBP** dataset (2,050 compounds, SMILES strings and a
binary permeability label) using only RDKit descriptors and fingerprints — no deep learning.

The headline number is deliberately the pessimistic one: performance on a **Bemis-Murcko scaffold split**,
where the test molecules are built on chemical cores the model has never seen.

## Results

| Split | Best model | Features | ROC-AUC | PR-AUC | F1 |
| --- | --- | --- | --- | --- | --- |
| **Scaffold (headline)** | Random Forest | descriptors + fingerprints | **0.875** | 0.887 | 0.810 |
| Random (stratified) | Random Forest | descriptors + fingerprints | 0.950 | 0.983 | 0.941 |

A random split flatters the model by **+0.075 ROC-AUC**. That gap is the point of this project: it is the
part of the score that comes from memorising chemical families rather than learning permeability.

Combining descriptors with fingerprints beat either alone, and the random forest beat both the linear model
and gradient boosting on every feature set. Full numbers for all 9 model × feature combinations and all
7 splits are in [`output/metrics_table.csv`](output/metrics_table.csv) and
[`output/results.json`](output/results.json).

### ROC curves on the scaffold test set
![ROC curves](output/fig1_roc_curves.png)

### Which descriptors matter
![Descriptor importance](output/fig2_feature_importance.png)

TPSA (polar surface area) and LogP (lipophilicity) dominate, which is what the medicinal-chemistry
literature would predict: small, greasy, non-polar molecules cross the barrier most easily.

### Where the model succeeds and fails
![Example molecules](output/fig3_molecules.png)

The two confident mistakes are instructive. Phenylbutazone is called permeable at P = 0.94 but labelled
otherwise; piperacillin, a large polar beta-lactam, looks impermeable to the model (P = 0.06) but is labelled
permeable. Several such labels in BBBP are themselves disputed.

## Why scaffold splitting matters

A random split scatters members of the same chemical series across train and test. If the training set
contains six beta-blockers, a seventh in the test set is close to a lookup, not a prediction — so the score
measures interpolation inside families the model already knows.

A scaffold split groups molecules by their Bemis-Murcko core (the ring systems and linkers, with side
chains stripped) and keeps every group wholly on one side of the split. The 2,039 valid compounds here fall
into **1,025 distinct scaffolds**, so this is a real constraint. The test set then measures the question
that matters for drug discovery: how does this do on a chemical series nobody has tested yet?

Two scaffold variants are reported:

- **Deterministic (headline).** Largest scaffold groups go to train, so the test set is made entirely of
  rare, singleton scaffolds — the hardest case, and the MoleculeNet convention. No seed involved.
- **Shuffled, 5 seeds.** Scaffold groups are shuffled before being assigned, giving a test set of mixed
  common and rare scaffolds. Best configuration: **ROC-AUC 0.862 ± 0.020** — close to the deterministic
  0.875, which says the headline is not an artefact of one lucky partition.
  See [`output/scaffold_robustness.csv`](output/scaffold_robustness.csv).

## Method

1. **Clean.** Every SMILES is parsed with `Chem.MolFromSmiles`. **11 of 2,050 fail** and are dropped, leaving
   **2,039 compounds: 1,560 permeable (76.5%) and 479 not (23.5%)**.
2. **Featurise.** Six physicochemical descriptors (`MolWt`, `MolLogP`, `TPSA`, `NumHDonors`,
   `NumHAcceptors`, `NumRotatableBonds`) and 2,048-bit Morgan fingerprints (radius 2, via
   `GetMorganGenerator`), used separately and concatenated.
3. **Split.** 80/20, scaffold and stratified-random.
4. **Train.** Logistic regression (standardised), random forest (500 trees), and
   `HistGradientBoostingClassifier`. All use `class_weight="balanced"` against the 76% positive rate.
5. **Evaluate.** ROC-AUC first, with PR-AUC and F1 alongside, since accuracy is misleading at this class
   balance — predicting "permeable" for everything already scores 76%.

## Run it

```bash
./get_data.sh                                  # downloads data/BBBP.csv
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py                      # ~1 minute; writes output/
```

Everything is seeded (`SEED = 42`) and reruns identically.

## Layout

| Path | Contents |
| --- | --- |
| `train.py` | The whole pipeline: cleaning, featurisation, splits, models, figures |
| `get_data.sh` | Downloads BBBP.csv from the DeepChem S3 mirror |
| `data/BBBP.csv` | MoleculeNet BBBP dataset |
| `output/fig1_roc_curves.png` | ROC curves, scaffold test set |
| `output/fig2_feature_importance.png` | Descriptor importances |
| `output/fig3_molecules.png` | Confident hits and confident misses, drawn |
| `output/metrics_table.csv` | Every model × feature × split result |
| `output/scaffold_robustness.csv` | ROC-AUC across 5 shuffled scaffold splits |
| `output/results.json` | Dataset stats, best models, all runs |
| `output/run_log.txt` | Console log of the last run |

## Limitations

- **Labels are coarse and partly disputed.** BBBP's binary `p_np` flag is assembled from heterogeneous
  published sources; it says nothing about *how much* of a compound crosses, and several entries are
  contested in the literature.
- **Small and imbalanced.** 2,039 compounds, 76.5% positive. The test set is ~408 molecules, so a ROC-AUC
  difference below roughly 0.03 between models should not be read as meaningful.
- **No active transport.** Descriptors and fingerprints capture passive diffusion well, but the barrier also
  has efflux pumps (notably P-glycoprotein) and active uptake that structure alone poorly predicts.
- **Thresholds are untuned.** F1 is reported at the default 0.5 cut-off; a deployed model would tune the
  threshold on a validation set for the cost of a false positive versus a false negative.
- **Importances are impurity-based.** `feature_importances_` is biased toward high-cardinality continuous
  features; permutation importance would be a fairer measure.

## Data source

Martins et al. (2012), *A Bayesian approach to in silico blood-brain barrier penetration modeling*, via
[MoleculeNet](https://moleculenet.org/datasets-1) and the DeepChem mirror of `BBBP.csv`.
