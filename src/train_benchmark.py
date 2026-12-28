import time
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

FEAT_DIR = Path("features")
RES_DIR = Path("results")
CM_DIR = RES_DIR / "confusion_matrices"
CM_DIR.mkdir(parents=True, exist_ok=True)

BACKBONES = ["resnet18", "mobilenetv2", "densenet121"]


def get_classifiers():
    return {
        "SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(C=0.1, max_iter=5000, random_state=42)
        ),
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        ),
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42)
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ),
    }


def main():
    results = []

    for backbone in BACKBONES:
        print(f"\n================ {backbone.upper()} ================")
        X_train = np.load(FEAT_DIR / f"{backbone}_X_train.npy")
        y_train = np.load(FEAT_DIR / f"{backbone}_y_train.npy")
        X_test = np.load(FEAT_DIR / f"{backbone}_X_test.npy")
        y_test = np.load(FEAT_DIR / f"{backbone}_y_test.npy")

        for clf_name, clf in get_classifiers().items():
            print(f"Training {backbone} -> {clf_name}...", end=" ", flush=True)

            # Train
            t0 = time.time()
            clf.fit(X_train, y_train)
            train_time = time.time() - t0

            # Predict
            t1 = time.time()
            y_pred = clf.predict(X_test)
            infer_time = time.time() - t1

            # Metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            # Save confusion matrix array for plotting later
            cm = confusion_matrix(y_test, y_pred)
            np.save(CM_DIR / f"{backbone}_{clf_name}_cm.npy", cm)

            results.append({
                "Backbone": backbone,
                "Classifier": clf_name,
                "Model": f"{backbone} -> {clf_name}",
                "Accuracy": round(acc * 100, 2),
                "Precision": round(prec * 100, 2),
                "Recall": round(rec * 100, 2),
                "F1_Score": round(f1 * 100, 2),
                "Train_Time_s": round(train_time, 2),
                "Infer_Time_s": round(infer_time, 2),
            })

            print(f"Acc: {acc*100:.2f}% | F1: {f1*100:.2f}% | Time: {train_time:.2f}s")

    df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
    out_csv = RES_DIR / "benchmark_results.csv"
    df.to_csv(out_csv, index=False)

    print("\n--- FINAL BENCHMARK LEADERBOARD ---")
    print(df[["Model", "Accuracy", "Precision", "Recall", "F1_Score", "Train_Time_s"]].to_string(index=False))
    print(f"\nSaved full results to: {out_csv}")


if __name__ == "__main__":
    main()