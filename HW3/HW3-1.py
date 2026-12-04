from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(Path(__file__).parent / "winequality-white.csv", sep=";")
X = df.drop(columns="quality").to_numpy()
y = df["quality"].to_numpy()

# 70% train / 10% validation / 20% test
X_rest, X_te, y_rest, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X_rest, y_rest, test_size=0.125, random_state=0)
print(f"train {len(y_tr)}, validation {len(y_val)}, test {len(y_te)}")

models = {
    "KNN": (
        lambda p: make_pipeline(StandardScaler(), KNeighborsRegressor(**p)),
        {
            "n_neighbors": list(range(1, 61)),
            "weights": ["uniform", "distance"],
            "p": [1, 1.5, 2, 3, 4],
        },
    ),
    "RandomForest": (
        lambda p: RandomForestRegressor(random_state=0, n_jobs=-1, **p),
        {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 3, 5, 8, 12, 16, 20],
            "min_samples_leaf": [1, 2, 3, 5, 8],
            "max_features": [0.2, 0.33, 0.5, 0.75, 1.0],
        },
    ),
}

for name, (make_model, grid) in models.items():
    params = list(ParameterGrid(grid))
    print(f"\n{name}: {len(params)} parameter sets (validation set has {len(y_val)} points)")

    val_mse, test_mse = [], []
    for p in params:
        model = make_model(p).fit(X_tr, y_tr)
        val_mse.append(mean_squared_error(y_val, model.predict(X_val)))
        test_mse.append(mean_squared_error(y_te, model.predict(X_te)))

    best = int(np.argmin(val_mse))  # selection based on validation set
    print(f"best params: {params[best]}")
    print(f"validation MSE = {val_mse[best]:.4f}")
    print(f"test MSE       = {test_mse[best]:.4f}")

    rho = spearmanr(val_mse, test_mse).correlation
    print(f"mean validation MSE over all sets = {np.mean(val_mse):.4f}, mean test MSE = {np.mean(test_mse):.4f}")
    print(f"Spearman correlation of validation vs. test MSE across all sets = {rho:.3f}")
