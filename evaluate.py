"""Evaluate the transaction classifiers and write data/metrics.json.

Two evaluations:
  * unseen merchants: whole merchants are held out (the `split` column), so the
    test set only contains merchants the model never saw. This is the number
    that matters for real statements.
  * random rows: a stratified 80/20 row split, where test rows are new noisy
    variants of merchants that also appear in training. Much easier; shown for contrast.

Models compared on the same splits:
  * embedding_logreg   - sentence embeddings + logistic regression (used by the app)
  * embedding_xgboost  - sentence embeddings + XGBoost (the original design)
  * tfidf_logreg       - character n-gram TF-IDF + logistic regression (baseline)

Run:  python evaluate.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from model import build_embedding_pipeline, build_embedding_xgboost, build_tfidf_baseline

DATA = Path(__file__).parent / "data"
MODELS = {
    "embedding_logreg": build_embedding_pipeline,
    "embedding_xgboost": build_embedding_xgboost,
    "tfidf_logreg": build_tfidf_baseline,
}
MAIN_MODEL = "embedding_logreg"


def run(X_train, y_train, X_test, y_test):
    scores, preds = {}, {}
    for name, builder in MODELS.items():
        pipe = builder().fit(X_train, y_train)
        pred = pipe.predict(X_test)
        scores[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 3),
            "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 3),
        }
        preds[name] = pred
    return scores, preds


def main():
    df = pd.read_csv(DATA / "transactions_labeled.csv")
    le = LabelEncoder().fit(df["category"])
    labels = list(le.classes_)
    y = le.transform(df["category"])
    results = {"n_rows": int(len(df)), "n_categories": len(labels), "categories": labels,
               "main_model": MAIN_MODEL}

    # 1) Unseen-merchant split
    tr, te = (df["split"] == "train").values, (df["split"] == "test").values
    scores, preds = run(df["description"][tr], y[tr], df["description"][te], y[te])
    test_df = df[te].assign(predicted=le.inverse_transform(preds[MAIN_MODEL]))
    errors = test_df[test_df["predicted"] != test_df["category"]]
    results["unseen_merchants"] = {
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "n_test_merchants": int(df.loc[te, "merchant"].nunique()),
        "scores": scores,
        "main_model_errors": errors[["description", "category", "predicted"]].to_dict(orient="records"),
    }
    print(f"=== Unseen merchants: {MAIN_MODEL} ===")
    print(classification_report(y[te], preds[MAIN_MODEL], target_names=labels, zero_division=0))

    # 2) Random row split
    X_tr, X_te, y_tr, y_te = train_test_split(df["description"], y, test_size=0.2,
                                              stratify=y, random_state=42)
    scores_r, _ = run(X_tr, y_tr, X_te, y_te)
    results["random_rows"] = {"n_train": int(len(X_tr)), "n_test": int(len(X_te)), "scores": scores_r}

    (DATA / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k]["scores"] for k in ("unseen_merchants", "random_rows")}, indent=2))
    print("\nMisclassified unseen-merchant rows:")
    for e in results["unseen_merchants"]["main_model_errors"]:
        print(f"  {e['description']!r}: {e['category']} -> {e['predicted']}")


if __name__ == "__main__":
    main()
