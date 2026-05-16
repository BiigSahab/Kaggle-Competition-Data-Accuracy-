import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import cohen_kappa_score
from sklearn.ensemble import ExtraTreesClassifier
import warnings
warnings.filterwarnings("ignore")

train = pd.read_csv("self_train.csv")
test  = pd.read_csv("self_test_wo_response.csv")

test_ids = test.pop("Id")
train.drop("Id", axis=1, inplace=True)
y = train.pop("Response")

high_miss = train.isnull().mean()
drop_cols = high_miss[high_miss > 0.73].index.tolist()
print(f"Dropping {len(drop_cols)} high-missing cols: {drop_cols}")
train.drop(columns=drop_cols, inplace=True)
test.drop(columns=drop_cols, errors="ignore", inplace=True)

train = pd.get_dummies(train, columns=["Product_Info_2"])
test  = pd.get_dummies(test,  columns=["Product_Info_2"])
train, test = train.align(test, join="left", axis=1, fill_value=0)

col_median = train.median()
train = train.fillna(col_median)
test  = test.fillna(col_median)

X  = train.values.astype(np.float32)
Xt = test.values.astype(np.float32)
print(f"Features: {X.shape[1]}, Train: {X.shape}, Test: {Xt.shape}")

TREE_PARAMS = dict(n_estimators=1750, max_features="log2",
                   min_samples_leaf=1, criterion="entropy",
                   max_depth=25, random_state=280, n_jobs=-1)
CLASSES  = np.arange(1, 9)
N_FOLDS  = 10
rskf     = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=280)

def qwk(a, b):
    return cohen_kappa_score(a.astype(int), b.astype(int), weights="quadratic")

oof_et_sum = np.zeros((len(X), 8))
oof_counts = np.zeros(len(X))
test_et    = np.zeros((len(Xt), 8))

print(f"\nRunning {N_FOLDS}-fold CV (5x2 repeated, ET entropy depth30)...")
for fold, (tr_idx, val_idx) in enumerate(rskf.split(X, y), 1):
    et = ExtraTreesClassifier(**TREE_PARAMS)
    et.fit(X[tr_idx], y.iloc[tr_idx])
    oof_et_sum[val_idx] += et.predict_proba(X[val_idx])
    test_et             += et.predict_proba(Xt) / N_FOLDS
    oof_counts[val_idx] += 1

    if fold % 5 == 0:
        et_preds = CLASSES[(oof_et_sum / oof_counts[:, None]).argmax(axis=1)]
        print(f"  After repeat {fold//5}  ET: {qwk(y, et_preds):.4f}")

oof_avg   = oof_et_sum / oof_counts[:, None]
oof_score = qwk(y, CLASSES[oof_avg.argmax(axis=1)])
print(f"\nOOF QWK: {oof_score:.4f}")

final_preds = CLASSES[test_et.argmax(axis=1)]
submission  = pd.DataFrame({"Id": test_ids.values, "Response": final_preds})
submission.to_csv("submission.csv", index=False)
print(f"\nDone! {submission.shape}")
print(submission["Response"].value_counts().sort_index())
