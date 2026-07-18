# MNIST Handwritten-Digit Classification

A supervised **multiclass classification** project on the MNIST dataset that compares three
algorithms from distinct model families — **Logistic Regression**, **K-Nearest Neighbors**,
and a **Support Vector Machine** — and studies *why* they rank the way they do. The focus is
choosing the right evaluation metric for the decision at hand, not chasing a single accuracy
figure.

Built with scikit-learn, pandas, NumPy, and Matplotlib in a single Jupyter notebook.

---

## Problem

MNIST contains **70,000 grayscale images** of handwritten digits, each a 28×28 grid flattened
to **784 pixel features** and labeled with one of **10 classes** (0–9). Predicting the correct
digit is a multiclass classification task. The ten classes are near-balanced (digit 5 at
9.02% to digit 1 at 11.25%), verified with a class-distribution chart and a grid of sample
digits.

**Dataset:** MNIST (LeCun et al., 2010), fetched from OpenML by the notebook — no data files
are committed.

---

## Approach

1. **Load & explore** — fetch MNIST from OpenML; confirm shape (70,000 × 784), pixel range
   (0–255), no missing values, and near-balanced classes.
2. **Leak-free split & scaling** — the canonical 60,000 / 10,000 train/test split (valid
   because the data arrives pre-shuffled), then **MinMax scaling to [0, 1]** fit on the
   training set only. Min-max is chosen deliberately over standardization: every pixel shares
   the same 0–255 range, and standardizing the near-constant border pixels divides by a
   standard deviation close to zero and blows them up.
3. **Three algorithms, three families** — **Logistic Regression** (a linear probabilistic
   baseline), **KNN** (instance-based, no assumption about the boundary), and an **RBF-kernel
   SVM** (maximum-margin, highly non-linear). For a fair, tractable comparison all three are
   trained on a **stratified 20,000-image subsample** (a full RBF-SVM on 60,000 images is
   quadratic and impractical) and evaluated on the **full 10,000-image test set**.
4. **Tuning & evaluation** — light 3-fold `GridSearchCV` (selecting `C=0.1` for Logistic
   Regression, `k=4` with distance weighting for KNN, and an RBF kernel with `C=10` for the
   SVM), then **accuracy, macro precision/recall/F1**, a **confusion matrix**, and a separate
   **binary 5-detector** to illustrate the precision/recall–ROC trade-off under class
   imbalance.

---

## Results

| Model | Test accuracy | Macro F1 | CV std |
|---|---|---|---|
| **Support Vector Machine (RBF)** | **0.9766** | tracks accuracy | 0.0014 |
| K-Nearest Neighbors | 0.9596 | tracks accuracy | 0.0020 |
| Logistic Regression | 0.9183 | tracks accuracy | 0.0013 |

The ranking **SVM > KNN > Logistic Regression** held across all four metrics and under
cross-validation, with tiny standard deviations. Because the classes are near-balanced, the
macro, weighted, and overall figures coincide.

![Accuracy, macro precision, recall, and F1 for the three classifiers](images/classification/model_comparison.png)

The SVM's confusion matrix is dominated by its diagonal; the residual errors are the ones a
human also makes — 4↔9, 5↔3, 7↔2 — with 9 and 7 the hardest digits and 1 and 0 the easiest.

![Confusion matrix for the SVM on the MNIST test set](images/classification/confusion_matrix_best.png)

Two further findings:

- **Metric choice matters under imbalance.** On the ~9%-positive binary 5-detector, accuracy
  hides the real picture: precision 0.9063, recall 0.8027, F1 0.8514, ROC-AUC 0.9697.
- **More data can rival a better algorithm.** Refitting on the full 60,000 images lifted KNN
  from 0.9596 to **0.9714** and Logistic Regression from 0.9183 to **0.9261**.

---

## Key takeaways

- The right metric depends on class balance and business cost — accuracy and macro scores
  agree on balanced data, but precision, recall, and ROC-AUC are the honest lens whenever one
  outcome is rare.
- Raising a decision threshold trades recall for precision; that trade is a deliberate
  business choice, not a default.
- More and better data can matter as much as a more sophisticated model.

---

## Repository structure

```
mnist-digit-classification/
├── mnist-digit-classification.ipynb   # the full workflow
├── images/classification/             # class distribution, samples, comparison, confusion matrix, ROC
├── README.md
└── .gitignore
```

MNIST is fetched at runtime and the reference textbook notebook is not tracked (see
`.gitignore`).

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install scikit-learn pandas numpy matplotlib jupyter
jupyter notebook mnist-digit-classification.ipynb
```

Run the notebook top to bottom; it fetches MNIST, tunes and evaluates all three models, and
writes the figures under `images/`. Developed on Python 3.9 with scikit-learn 1.6, seeds
fixed at 42 for reproducibility.

---

## References

- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*
  (3rd ed.). O'Reilly Media. — the workflow adapted here.
- LeCun, Y., Cortes, C., & Burges, C. J. C. (2010). *The MNIST database of handwritten
  digits.*
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3),
  273–297.
- Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions
  on Information Theory, 13*(1), 21–27.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*,
  2825–2830.
