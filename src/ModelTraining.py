import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import clone

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, confusion_matrix

#pipeline imports
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

from xgboost import XGBClassifier

from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    RepeatedStratifiedKFold,
    cross_validate)

import joblib

from FeatureImportance import cv_permutation_importance

seed = 1234

# Setting up the dataset as we did in the ipynb file
df = pd.read_csv(
    "arrhythmia/arrhythmia.data",
    header=None,
    na_values="?"
)
X = df.iloc[:, :-1].copy()
# rename the columns into c(1 based index)
X.columns = [f"c{i}" for i in range(1, 280)]
constant_cols = list(X.columns[X.nunique() <= 1])
X = X.drop(columns=list(constant_cols) + ["c14"])
X.loc[X["c3"] > 250, "c3"] = np.nan
y = (df.iloc[:, -1] != 1).astype(int)

nominal = ["c2"] + [f"c{c}" for ch in range(12)
                            for c in range(16+12*ch + 6, 16 + 12*ch + 12)]

binary_cols = [c for c in nominal if c in X.columns]
numeric_cols = [c for c in X.columns if c not in binary_cols]


def make_pipeline(clf, use_pca=False):
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),   # Add flag column 0/1 if value was imputed
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=0.95) if use_pca else "passthrough")       # Use enough components to capture 95% of data
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("bin", SimpleImputer(strategy="most_frequent"), binary_cols)
    ])
    return Pipeline([("prep", prep), ("clf", clf)])


def tune_and_evaluate(clf, param_distributions, X, y, n_iter=30, scoring="f1",
                      n_repeats=3, seed=seed):
    pipe = make_pipeline(clf)
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(pipe, param_distributions, n_iter=n_iter, scoring=scoring,
                                cv=inner, n_jobs=-1, random_state=seed)

    metrics = ["recall", "precision", "f1", "roc_auc"]
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed + 1)
    res = cross_validate(search, X, y, cv=outer, scoring=metrics, return_estimator=True)
    nested = {m: (res[f"test_{m}"].mean(), res[f"test_{m}"].std()) for m in metrics}
    picked = [e.best_params_ for e in res["estimator"]]

    search.fit(X, y)   # final configuration, tuned on all the data
    return {"nested_scores": nested, "picked_per_fold": picked,
            "best_params": search.best_params_, "best_model": search.best_estimator_}

def model_exists(name):
    return Path(f"models/{name}.joblib").exists()

def ensemble_exists(name):
    return Path(f"ensembles/{name}.joblib").exists()


def plot_confusion_matrix(model, X, y, threshold=0.5, cross_validate=True,
                          labels=("No arrhythmia", "Arrhythmia"), title=None, seed=seed, save=False,
                          name=None):
    if cross_validate:   # every patient is predicted by a model that never saw them
        proba = cross_val_predict(clone(model), X, y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                  method="predict_proba")[:, 1]
    else:                # X, y must be held-out data the model was NOT trained on
        proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    cm = confusion_matrix(y, pred)                      # rows: actual, columns: predicted
    pct = cm / cm.sum(axis=1, keepdims=True)            # each row sums to 100%
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    auc = roc_auc_score(y, proba)                       # uses the probabilities, so it ignores the threshold

    fig, ax = plt.subplots(figsize=(5, 4.8))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0%})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=13)
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title or f"Confusion matrix (threshold = {threshold})")
    fig.text(0.5, 0.045, f"Recall {tp/(tp+fn):.2f}  |  Specificity {tn/(tn+fp):.2f}  |  Precision {precision:.2f}  |  F1 {f1:.2f}",
             ha="center")
    fig.text(0.5, 0.01, f"ROC AUC {auc:.2f}", ha="center")
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    if save:
        plt.savefig(f"{name}.png")
    plt.show()
    return cm


if not model_exists("LR"):
    # Logistic Regression
    print("LR starting training")
    LR_DIST = {
        "clf__C": loguniform(1e-4, 1e2),
        "clf__l1_ratio": [0, 1],
        # "clf__penalty": ["l1", "l2"], # The old, depracated version
        "clf__class_weight": [None, "balanced"],
        "prep__num__pca": ["passthrough", PCA(n_components=0.95)],
    }

    out_lr = tune_and_evaluate(LogisticRegression(solver='liblinear', max_iter=5000),
                            LR_DIST, X, y, n_iter=50)
    joblib.dump(out_lr, "models/LR.joblib")
    print("LR finished training")


if not model_exists("XGB"):
    # XGBoost
    print("XGB starting training")
    XGB_DIST = {
        "clf__n_estimators": randint(100, 600),            # number of trees
        "clf__learning_rate": loguniform(0.01, 0.3),       # contribution of each tree
        "clf__max_depth": randint(2, 7),                   # depth of each tree
        "clf__min_child_weight": randint(1, 6),            # min "evidence" needed to split
        "clf__subsample": uniform(0.6, 0.4),               # fraction of patients per tree (0.6-1.0)
        "clf__colsample_bytree": uniform(0.3, 0.7),        # fraction of features per tree (0.3-1.0)
        "clf__reg_lambda": loguniform(0.1, 10),            # L2 regularization
        "clf__scale_pos_weight": [1, 1.18],                # 1.18 ≈ 245/207, XGBoost's version of class_weight
        "prep__num__pca": ["passthrough", PCA(n_components=0.95)],
    }
    xgb = XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=1)
    out_xgb = tune_and_evaluate(xgb, XGB_DIST, X, y, n_iter=45)
    joblib.dump(out_xgb, "models/XGB.joblib")
    print("XGB finished training")




if not model_exists("KNN"):
    # KNN
    print("KNN starting training")
    KNN_DIST = {
        "clf__n_neighbors": list(range(1, 32, 2)),
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["euclidean", "manhattan"],
        "prep__num__pca": ["passthrough", PCA(n_components=0.95)]
    }

    knn = KNeighborsClassifier()
    out_knn = tune_and_evaluate(knn, KNN_DIST, X, y, n_iter=60)
    joblib.dump(out_knn, "models/KNN.joblib")
    print("KNN finished training")



if not model_exists("MLP_sklearn"):
    # MLP (sklearn)
    print("MLP_sklearn starting training")
    MLP_DIST = {
        "clf__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
        "clf__alpha": loguniform(1e-4, 1e-1),
        "clf__learning_rate_init": loguniform(1e-4, 1e-2),
        "clf__activation": ['relu', 'tanh'],
        "prep__num__pca": ["passthrough", PCA(n_components=.95)]
    }
    mlp = MLPClassifier(max_iter=500, early_stopping=True, n_iter_no_change=15, random_state=seed)
    out_mlp = tune_and_evaluate(mlp, MLP_DIST, X, y, n_iter=35)
    joblib.dump(out_mlp, "models/MLP_sklearn.joblib")
    print("MLP_sklearn finished training")



if not model_exists("RF"):
    # Random forest
    print("RF starting training")
    RF_DIST = {
        "clf__n_estimators": randint(100, 250),
        "clf__max_depth": [None, 4, 8, 12],
        "clf__min_samples_leaf": randint(1, 8),
        "clf__max_features": uniform(0.05, 0.35),     # samples between 0.05 and 0.40
        "prep__num__pca": ["passthrough", PCA(n_components=0.95)]
    }
    rf = RandomForestClassifier(random_state=seed)
    out_rf = tune_and_evaluate(rf, RF_DIST, X, y, n_iter=40)
    joblib.dump(out_rf, "models/RF.joblib")
    print("RF finished training")



if not model_exists("MLP_pytorch"):
    # MLP (pytorch)
    from TorchMLPWrapper import TorchMLPClassifier

    print("MLP_pytorch starting training")
    MLP_DIST = {
        "clf__hidden_dim": randint(16, 129),
        "clf__n_layers": randint(1, 4),
        "clf__dropout": uniform(0.0, 0.5),
        "clf__lr": loguniform(1e-4, 1e-2),
        "clf__weight_decay": loguniform(1e-6, 1e-2),
        "clf__epochs": randint(30, 201),
        "clf__pos_weight": [1.0, 1.18],               # same idea as XGBoost's scale_pos_weight
        "prep__num__pca": ["passthrough", PCA(n_components=0.95)],
    }

    mlp = TorchMLPClassifier(random_state=seed)
    out_pytorch_mlp = tune_and_evaluate(mlp, MLP_DIST, X, y, n_iter=30)
    joblib.dump(out_pytorch_mlp, "models/MLP_pytorch.joblib")
    print("MLP_pytorch finished training")


# Dummy not saved here since it doesn't take much time to train it

out_knn = joblib.load("models/KNN.joblib")
out_lr = joblib.load("models/LR.joblib")
out_mlp = joblib.load("models/MLP_sklearn.joblib")
out_mlp_pytorch = joblib.load("models/MLP_pytorch.joblib")
out_rf = joblib.load("models/RF.joblib")
out_xgb = joblib.load("models/XGB.joblib")


# Plot and save the confusion matrices first
for out, name in zip([out_lr, out_xgb, out_knn, out_mlp, out_rf, out_mlp_pytorch],
                ["Logistic Regression", "XGBoost", "KNN", "MLP Sklearn", "Random Forest", "MLP pytorch"]):
    if not Path(f"models/{name}_cm.png").exists():
        plot_confusion_matrix(out["best_model"], X, y, title=f"{name} (cross-validated)", save=True, name=f"models/{name}_cm")


# Ensemble training
from sklearn.ensemble import VotingClassifier, StackingClassifier 
# Ensemble members: the best pipeline from each separate tune_and_evaluate call


members = [("lr",  out_lr["best_model"]),
           ("rf",  out_rf["best_model"]),
           ("xgb", out_xgb["best_model"]),
           ("mlp", out_mlp["best_model"])]

vote  = VotingClassifier(members, voting="soft")
stack = StackingClassifier(members, final_estimator=LogisticRegression(max_iter=2000),
                           cv=5, stack_method="predict_proba")

ensembles = {"Soft voting": vote, "Stacking": stack}
singles = {"LR": out_lr["best_model"], "RF": out_rf["best_model"],
           "XGB": out_xgb["best_model"], "MLP": out_mlp["best_model"]}

cv = StratifiedKFold(5, shuffle=True, random_state=seed)
scoring = ["roc_auc", "recall", "precision", "f1"]

# 1. Score the singles and ensembles on the same folds
if not ensemble_exists("overall_data"):
    rows = {}
    for name, model in {**singles, **ensembles}.items():
        r = cross_validate(model, X, y, cv=cv, scoring=scoring)
        rows[name] = {m: f"{r[f'test_{m}'].mean():.3f} ± {r[f'test_{m}'].std():.3f}" for m in scoring}
    joblib.dump(pd.DataFrame(rows).T.to_string(), "ensembles/overall_data.joblib")


for name, ens in ensembles.items():
    if not Path(f"ensembles/{name}_cm.png"):
        plot_confusion_matrix(ens, X, y, title=f"{name} (cross-validated)", save=True, name=f"ensembles/{name}_cm")
        
    if not ensemble_exists(name):
        joblib.dump(cv_permutation_importance(lambda: clone(ens), X, y, n_repeats=3), f"ensembles/{name}_importance.joblib")
    