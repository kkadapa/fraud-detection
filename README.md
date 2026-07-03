# Credit Card Fraud Detection (Classic ML Portfolio Project)

An end-to-end, supervised learning project: binary
classification on a highly imbalanced dataset, using scikit-learn,
XGBoost, and imbalanced-learn.

This is deliberately a **classic ML** project (not LLM/agentic) — a good
counterweight in a portfolio that's otherwise heavy on GenAI, to show you
can talk fluently about the fundamentals: train/test splits, class
imbalance, precision/recall tradeoffs, model comparison.

## What this project actually does (plain-English summary)

**The goal:** teach a computer to spot fraudulent credit card transactions
by showing it thousands of past examples of "fraud" and "not fraud," then
testing whether it can correctly flag fraud it hasn't seen before.

**Step 1 — Created a practice dataset.**
Real credit card data is private and hard to get legally, so instead I
generated a *fake but realistic* dataset: 50,000 made-up transactions,
where only about 1 in 600 (0.17%) is fraud — which mirrors how rare fraud
actually is in real life. That rarity is what makes this problem hard: if
a model just guessed "not fraud" for every single transaction, it would
be right 99.8% of the time and still be useless, because it would catch
zero actual fraud.

**Step 2 — Trained three different models and compared them.**
Think of this like getting three different analysts to review the same
transactions and learn to spot patterns, then grading each one:
- A simple, easy-to-explain one (Logistic Regression)
- A more flexible one that looks at combinations of clues (Random Forest)
- A more sophisticated one that usually performs best on this kind of
  problem (XGBoost)

The best performer, XGBoost, correctly caught about 41% of the fraud in
the test set, and when it *did* flag something as fraud, it was right
100% of the time (no false alarms). That trade-off — catching fewer
fraud cases but never crying wolf — is a legitimate, common choice in
fraud systems, and it can be tuned depending on how much a business is
willing to annoy legitimate customers versus how much fraud it's willing
to miss.

**Step 3 — Saved the trained model to disk.**
The winning model was saved as a file (`models/best_model.joblib`) so it
can be reloaded later and used to make predictions on new transactions
without having to retrain it from scratch.

**A couple of setup hiccups along the way (and how they were fixed):**
- The computer was missing a small system component (called "OpenMP")
  that one of the modeling tools needs to run. Installed it with a single
  Homebrew command (`brew install libomp`) — a one-time fix.
- The scripts expected two folders, `data/` and `models/`, to already
  exist so they'd have somewhere to save their output. Created both
  folders manually before rerunning.

Nothing here used any real customer data — it's entirely a self-contained
practice exercise using generated data.

## Project structure
```
fraud-detection/
├── data/
│   ├── sample_small.csv      # 2,000-row sample, committed to git
│   └── creditcard.csv        # full 50k-row dataset, generated locally (gitignored)
├── models/                   # trained model + metrics land here (gitignored)
├── generate_data.py          # builds the synthetic dataset
├── train.py                  # main pipeline: split, train, evaluate, save
├── smote_experiment.py       # class_weight vs SMOTE comparison
├── requirements.txt
└── README.md
```

## 1. Setup (free tools only)
- Python 3.10+ (already on most machines)
- VS Code + the **Claude Code** extension — yes, you can absolutely use it
  for this. Point it at this folder and ask it to run tests, explain a
  metric, or extend the pipeline (e.g. "add a threshold-tuning script").
  It's a good habit for interviews too: being able to say "I used an
  AI pair-programmer for boilerplate and iterated on the modeling
  decisions myself" is a legitimate, increasingly expected answer.
- No paid services, no cloud GPU needed — this trains in seconds on CPU.

```bash
git clone <your-new-repo-url> fraud-detection
cd fraud-detection
python3 -m venv .venv && source .venv/bin/activate      # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## 2. Generate the data
```bash
python generate_data.py
```
This creates `data/creditcard.csv`: 50,000 transactions, 28 anonymized
PCA-style features (`V1`...`V28`, mirroring the real Kaggle dataset's
schema), plus `Time`, `Amount`, and the target `Class` (1 = fraud). Fraud
rate is ~0.17%, matching the real-world dataset's extreme imbalance.

**Using the real Kaggle dataset instead:** download
`creditcard.csv` from the "Credit Card Fraud Detection" dataset on Kaggle
(free account required), drop it into `data/`, and everything else in this
repo works unchanged — the schema matches by design. Worth doing before
you actually publish, so you can say you validated on the real dataset.

## 3. Train and evaluate
```bash
python train.py
```
What it does, step by step:
1. **Load** the CSV into a pandas DataFrame.
2. **Split 80/20** with `train_test_split(..., stratify=y)`. Stratification
   matters here — with only ~0.17% positive class, a plain random split
   risks very few (or zero) fraud examples landing in your test set.
3. **Scale** `Time` and `Amount` with `StandardScaler` (the `V*` features
   are already PCA-normalized). Tree models don't need scaling, but
   Logistic Regression does — the script scales once and reuses it fairly
   across models.
4. **Train three models:**
   - `LogisticRegression(class_weight="balanced")` — a fast, interpretable
     baseline.
   - `RandomForestClassifier(class_weight="balanced_subsample")` — handles
     nonlinearities, resistant to overfitting on this scale of data.
   - `XGBClassifier(scale_pos_weight=...)` — usually the strongest
     performer on tabular imbalanced data; `scale_pos_weight` is XGBoost's
     lever for imbalance (ratio of negative to positive class counts).
5. **Evaluate** with precision, recall, F1, ROC-AUC, and **PR-AUC**
   (average precision). See "Why not just accuracy?" below.
6. **Save** the best model (by PR-AUC) to `models/best_model.joblib`.

### Why not just accuracy?
With 99.8% of transactions legitimate, a model that predicts "not fraud"
every single time scores 99.8% accuracy while catching zero fraud. That's
the single most common trap in fraud-detection interview questions —
naming it unprompted is a strong signal. **PR-AUC** (precision-recall
area under curve) and **recall at a fixed precision** are the metrics that
actually matter, because they reflect the tradeoff a fraud team cares
about: catch more fraud (recall) vs. don't annoy too many legitimate
customers with false declines (precision).

## 4. Compare class_weight vs. SMOTE
```bash
python smote_experiment.py
```
This is a common interview follow-up: "how would you handle the
imbalance?" There are two families of answer:
- **Algorithm-level**: `class_weight="balanced"` — reweights the loss
  function so misclassifying the minority class costs more. No new data
  created, no risk of overfitting to synthetic points.
- **Data-level**: **SMOTE** (Synthetic Minority Oversampling) — generates
  synthetic minority-class examples by interpolating between real ones.
  Critical detail worth stating explicitly: **resample after the
  train/test split, and only on the training fold** — resampling before
  the split lets synthetic points "leak" information from the test set,
  inflating your reported metrics.

## 5. Push to GitHub
```bash
git init
git add .
git commit -m "Credit card fraud detection: sklearn/XGBoost baseline with imbalance handling"
git branch -M main
git remote add origin https://github.com/kkadapa/fraud-detection.git
git push -u origin main
```
(Create the empty repo on github.com first, or use `gh repo create
fraud-detection --public --source=. --push` if you have the GitHub CLI.)

## Talking points for interviews
- *"I split 80/20 with stratification because the fraud class is under
  0.2% of the data — a naive random split risks near-zero positives in
  the test set."*
- *"I compared Logistic Regression as an interpretable baseline against
  Random Forest and XGBoost, since tree ensembles typically win on
  tabular data with nonlinear feature interactions."*
- *"I used PR-AUC rather than accuracy as the primary metric, because
  accuracy is misleading under 99.8% class imbalance."*
- *"For imbalance, I compared algorithm-level reweighting (`class_weight`)
  against data-level resampling (SMOTE), and I made sure SMOTE was only
  applied to the training fold to avoid data leakage."*
- *"In production, model choice depends on the deployment constraint: I'd
  pick the model that hits a target recall at an acceptable false-positive
  rate — chosen by picking an operating point on the precision-recall
  curve — not just the model with the best single aggregate metric."*

## Extending this project (good "what would you do next" answers)
- Threshold tuning: pick the decision threshold that hits a target
  recall/precision rather than defaulting to 0.5.
- Feature importance / SHAP values on the XGBoost model, for
  explainability — relevant in a regulated-industry (banking) context.
- Wrap `best_model.joblib` in a small FastAPI endpoint for a "deploy it"
  talking point.
- Track experiments with MLflow (free, local) instead of a flat JSON file.
