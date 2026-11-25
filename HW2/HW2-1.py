"""We have provided a dataset from taxi trips taken in NYC in taxi
total columns, 7 features and 1 target (trip
trips.parquet. It contains 8
duration, in minutes). The 7 features (pickup/dropoff
coordinates and time-of-day, day-of-week and day-of-year) have already been standardized

Define a multi-layer perceptron in
PyTorch or JAX that outputs a conditional mean and standard deviation, and fit this on the taxi
trip dataset. 
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score
import copy

from pathlib import Path

df = pd.read_parquet(Path(__file__).parent / "taxi_trips.parquet")
X = df.drop(columns=df.columns[4]).to_numpy(dtype=np.float32)
y = df.iloc[:, 4].to_numpy(dtype=np.float32)
# Check number of entries and features
# print(f"n = {len(df)} rows, features = {list(df.drop(columns=df.columns[4]).columns)}, y-values = {df.columns[4]}")

# Train/validation/test split (60/20/20)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=0)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=0)

X_train_t, X_val_t, X_test_t = torch.tensor(X_train), torch.tensor(X_val), torch.tensor(X_test)
y_train_t, y_val_t, y_test_t = torch.tensor(y_train), torch.tensor(y_val), torch.tensor(y_test)

# Baseline: gradient boosting
gbr = GradientBoostingRegressor(n_estimators=50)
gbr.fit(X_train, y_train)
gbr_std = torch.tensor(np.std(y_val - gbr.predict(X_val)), dtype=torch.float32)
print(f"R²: {gbr.score(X_test, y_test):.3f}")


class MLP(nn.Module):
    """
    MLP that outputs a conditional mean and standard deviation of trip duration.
    """
 
    def __init__(self, input_dim=7):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2), # 2 outputs
        )
 
    def forward(self, x):
        out = self.layers(x)
        mean = out[:, 0]
        std = nn.functional.softplus(out[:, 1]) + 1e-3 # softplus
        return mean, std
    
mlp = MLP()
with torch.no_grad():  # initial predictions
    last_layer = mlp.layers[-1]
    avg = y_train_t.mean()
    spread = y_train_t.std()
    start_values = torch.stack([avg, spread])
    last_layer.bias.copy_(start_values)
    
loss_func = nn.GaussianNLLLoss()
optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3)
loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=1024, shuffle=True)

best_val_loss, best_weights = float("inf"), None
for epoch in range(10):
    for inputs, targets in loader:
        mean, std = mlp(inputs)
        loss = loss_func(mean, targets, std**2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    with torch.no_grad():
        val_mean, val_std = mlp(X_val_t)
        val_loss = loss_func(val_mean, y_val_t, val_std**2)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_weights = copy.deepcopy(mlp.state_dict())
mlp.load_state_dict(best_weights) # save weights
 
with torch.no_grad():
    mean, std = mlp(X_test_t)
print(f"Test NLL = {loss_func(mean, y_test_t, std**2).item():.3f}")
    
# MLP compares with the baseline
gbr_pred = gbr.predict(X_test)
mlp_pred = mean.numpy()
print(f"Gradient boosting: RMSE = {mean_squared_error(y_test, gbr_pred) ** 0.5:.2f} min, R² = {r2_score(y_test, gbr_pred):.3f}")
print(f"MLP: RMSE = {mean_squared_error(y_test, mlp_pred) ** 0.5:.2f} min, R² = {r2_score(y_test, mlp_pred):.3f}")

gbr_std = torch.tensor(np.std(y_train - gbr.predict(X_train)))
gbr_nll = loss_func(torch.tensor(gbr_pred, dtype=torch.float32), y_test_t, gbr_std.expand_as(y_test_t) ** 2)
print(f"Gradient boosting negative likelihood = {gbr_nll.item():.3f}")


# Predict the probability of a trip less than 45 minutes
with torch.no_grad():
    mean, std = mlp(X_test_t)
    normal_cdf_45 = torch.distributions.Normal(0, 1).cdf((45 - mean) / std) # probability distribution of trip duration given x
actual_outcome = [1 if y < 45 else 0 for y in y_test_t]

# Brier score
BS = 0
for i in range(len(normal_cdf_45)):
    BS += (normal_cdf_45[i] - actual_outcome[i]) ** 2
BS = BS / len(normal_cdf_45)

# Classification evaluation
num_correct = 0
for i in range(len(normal_cdf_45)):
    if (normal_cdf_45[i] > 0.5) == (actual_outcome[i] == 1):
        num_correct += 1
per_correct = num_correct / len(normal_cdf_45)

print(f"The Brier score is {BS.item():.4f} and the accuracy is {per_correct:.1%}.")