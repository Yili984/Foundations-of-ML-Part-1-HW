import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Load and format LaLonde observational data (from the notebook)
def make_data_lalonde(df):
    df_new = df.drop(['nodegree'], axis=1)
    df_new['pos74'] = (df_new['RE74'] > 0).astype(int)
    df_new['pos75'] = (df_new['RE75'] > 0).astype(int)
    df_new['treatment'] = df_new['treatment'].astype(int)
    return df_new

col_names = ['treatment', 'age', 'education', 'black',
             'hispanic', 'married', 'nodegree', 'RE74', 'RE75', 'RE78']
control = pd.read_csv('https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/psid_controls.txt', header=None, sep=r"\s\s", names=col_names, engine='python')
treatment = pd.read_csv('https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/nswre74_treated.txt', header=None, sep=r"\s\s", names=col_names, engine='python')

lalonde1 = pd.concat([control, treatment]).reset_index(drop=True)
lalonde1 = make_data_lalonde(lalonde1)

confounders = lalonde1.drop(columns=['RE78', 'treatment'])
outcome = lalonde1['RE78']
treatment = lalonde1['treatment']

# Outcome model
def make_Q_model():
    return RandomForestRegressor(random_state=RANDOM_SEED, n_estimators=500, max_depth=None, n_jobs=-1)

# Cross-fitting helper
# `groups` labels which original unit each row came from. Folds are split by group,
# so bootstrap duplicates of the same unit never land in both train and test.
# With groups=None every row is its own group, giving the same folds as plain KFold.
def outcome_k_fold_fit_and_predict(make_model, X, y, A, n_splits, groups=None):
    predictions0 = np.full_like(A, np.nan, dtype=float)
    predictions1 = np.full_like(y, np.nan, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    X_w_treatment = X.copy()
    X_w_treatment["A"] = A
    X0 = X_w_treatment.copy()
    X0["A"] = 0
    X1 = X_w_treatment.copy()
    X1["A"] = 1

    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    uniq = np.unique(groups)
    for _, test_groups in kf.split(uniq):
        in_test = np.isin(groups, uniq[test_groups])
        train_index, test_index = np.where(~in_test)[0], np.where(in_test)[0]
        X_train = X_w_treatment.loc[train_index]
        y_train = y.loc[train_index]
        q = make_model()
        q.fit(X_train, y_train)
        predictions0[test_index] = q.predict(X0.loc[test_index])
        predictions1[test_index] = q.predict(X1.loc[test_index])

    return predictions0, predictions1

# (c) Plug-in ATT: average Q1 - Q0 over the treated
def att_plugin(Q0, Q1, A):
    t = (A == 1).values
    return (Q1[t] - Q0[t]).mean()

Q0, Q1 = outcome_k_fold_fit_and_predict(make_Q_model, X=confounders, y=outcome, A=treatment, n_splits=10)
tau_hat = att_plugin(Q0, Q1, treatment)
print(f"(c) Plug-in ATT estimate: {tau_hat}")

# (d) Bootstrap 95% CI
B = 100  # each replicate refits 10 forests of 500 trees
for b in range(B):
    idx = np.random.choice(len(lalonde1), len(lalonde1), replace=True)
    sample = lalonde1.iloc[idx].reset_index(drop=True)
    X_b = sample.drop(columns=['RE78', 'treatment'])
    y_b = sample['RE78']
    A_b = sample['treatment']
    Q0_b, Q1_b = outcome_k_fold_fit_and_predict(make_Q_model, X=X_b, y=y_b, A=A_b, n_splits=10, groups=idx)
    boot.append(att_plugin(Q0_b, Q1_b, A_b))

lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"(d) Bootstrap 95% CI: [{lo}, {hi}]")
