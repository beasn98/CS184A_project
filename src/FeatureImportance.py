import os
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from sklearn.base import clone

import joblib

seed = 1234

CHANNELS = ["DI", "DII", "DIII", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GENERAL = {1: "Age", 2: "Sex", 3: "Height", 4: "Weight", 5: "QRS duration", 6: "P-R interval",
           7: "Q-T interval", 8: "T interval", 9: "P interval", 10: "QRS vector angle",
           11: "T vector angle", 12: "P vector angle", 13: "QRST vector angle",
           14: "J vector angle", 15: "Heart rate"}
WIDTH = ["Q width", "R width", "S width", "R' width", "S' width", "# intrinsic deflections",
         "ragged R", "diphasic R", "ragged P", "diphasic P", "ragged T", "diphasic T"]
AMP = ["JJ amplitude", "Q amplitude", "R amplitude", "S amplitude", "R' amplitude",
       "S' amplitude", "P amplitude", "T amplitude", "QRSA", "QRSTA"]

def feature_label(col):                       # col looks like "c162"
    n = int(col[1:])
    if n <= 15:
        return GENERAL[n]
    if n < 160:
        ch, k = divmod(n - 16, 12)
        return f"{CHANNELS[ch]} {WIDTH[k]}"
    ch, k = divmod(n - 160, 10)
    return f"{CHANNELS[ch]} {AMP[k]}"

def cv_permutation_importance(model_fn, X, y, scoring="roc_auc", n_repeats=10, seed=seed, n_jobs=max(1, (os.cpu_count() or 1) - 1)):
    imps = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        model = model_fn().fit(X.iloc[tr], y.iloc[tr])
        r = permutation_importance(model, X.iloc[te], y.iloc[te], scoring=scoring,
                                   n_repeats=n_repeats, random_state=seed, n_jobs=n_jobs)
        imps.append(r.importances_mean)
    imps = np.array(imps)
    return (pd.DataFrame({"feature": [feature_label(c) for c in X.columns], "column": X.columns,
                          "importance": imps.mean(0), "sd_across_folds": imps.std(0)})
              .sort_values("importance", ascending=False).reset_index(drop=True))


if (__name__ == "__main__"):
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



    out_knn = joblib.load("models/KNN.joblib")
    out_lr = joblib.load("models/LR.joblib")
    out_mlp = joblib.load("models/MLP_sklearn.joblib")
    out_mlp_pytorch = joblib.load("models/MLP_pytorch.joblib")
    out_rf = joblib.load("models/RF.joblib")
    out_xgb = joblib.load("models/XGB.joblib")

    def save(value, name):
        joblib.dump(value, f"feature_importance/{name}_importance.joblib")
        print(f"finished dumping {name}")


    imp_knn = cv_permutation_importance(lambda: clone(out_knn["best_model"]), X, y)
    save(imp_knn, "KNN")
    imp_lr = cv_permutation_importance(lambda: clone(out_lr["best_model"]), X, y)
    save(imp_lr, "LR")
    imp_mlp = cv_permutation_importance(lambda: clone(out_mlp["best_model"]), X, y)
    save(imp_mlp, "MLP_sklearn")
    imp_mlp_pytorch = cv_permutation_importance(lambda: clone(out_mlp_pytorch["best_model"]), X, y)
    save(imp_mlp_pytorch, "MLP_pytorch")
    imp_rf = cv_permutation_importance(lambda: clone(out_rf["best_model"]), X, y)
    save(imp_rf, "RF")
    imp_xgb = cv_permutation_importance(lambda: clone(out_xgb["best_model"]), X, y)
    save(imp_xgb, "XGB")