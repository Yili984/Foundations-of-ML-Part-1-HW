import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path

# Load data
folder = Path(__file__).parent
train = pd.read_csv(folder / "train.csv")
val = pd.read_csv(folder / "val.csv")
test = pd.read_csv(folder / "test.csv")
print(train.shape, val.shape, test.shape)

X_train, y_train = train[["x1", "x2"]].to_numpy(), train["y"].to_numpy()
X_val, y_val = val[["x1", "x2"]].to_numpy(), val["y"].to_numpy()


# Visualization
plt.figure()
plt.tricontourf(X_train[:, 0], X_train[:, 1], y_train, levels=30)  # color = y
plt.colorbar(label="y")
plt.xlim(-3, 3)
plt.ylim(-3, 3)
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Training data")
plt.show()


# Random sink + ridge regression
def rks_features(X, W, b):
    proj = X @ W + b # shape (n, h)
    return np.hstack([np.sin(proj), np.cos(proj)])  # (n, 2h)

h = 150 # number of (sin, cos) pairs, so 300 features
lam = 1e-2  # ridge strength
sigmas = np.logspace(-2, 1.5, 30)

rks_train_mse, rks_val_mse = [], []
for sigma in sigmas:
    rng = np.random.default_rng(0)                  
    W = rng.normal(0, 1 / sigma, size=(2, h)) # w_j ~ N(0, I / sigma^2)
    b = rng.uniform(0, 2 * np.pi, size=h) # b_j ~ U[0, 2pi]

    Z_train = rks_features(X_train, W, b)
    Z_val = rks_features(X_val, W, b)

    # Ridge regression closed form: w = (Z^T Z + lam*I)^-1 Z^T y
    y_mean = y_train.mean()
    w = np.linalg.solve(Z_train.T @ Z_train + lam * np.eye(2 * h), Z_train.T @ (y_train - y_mean))

    rks_train_mse.append(np.mean((Z_train @ w + y_mean - y_train) ** 2))
    rks_val_mse.append(np.mean((Z_val @ w + y_mean - y_val) ** 2))

    # Keep the best model so far
    if rks_val_mse[-1] == min(rks_val_mse):
        best_W, best_b, best_w, best_y_mean = W, b, w, y_mean

best_i = np.argmin(rks_val_mse)
print(f"RKS best sigma = {sigmas[best_i]:.3g}, "
      f"train MSE = {rks_train_mse[best_i]:.4f}, val MSE = {rks_val_mse[best_i]:.4f}")

def plot_sweep(xs, train_mse, val_mse, best_x, xlabel, title, log2_x=False):
    plt.figure(figsize=(6, 4))
    plot = plt.semilogx if log2_x else plt.loglog
    kwargs = {"base": 2} if log2_x else {}
    plot(xs, train_mse, marker="o", label="train MSE", **kwargs)
    plot(xs, val_mse, marker="o", label="validation MSE", **kwargs)
    plt.axvline(best_x, color="r", linestyle="--", label=f"best = {best_x:.3g}")
    plt.xlabel(xlabel)
    plt.ylabel("MSE")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_sweep(sigmas, rks_train_mse, rks_val_mse, sigmas[best_i], "sigma", "RKS train vs. validation MSE")


# MLP
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

# Vary hidden-layer dimension; lr, epochs and seed stay fixed
hidden_dims = [2, 4, 8, 16, 32, 64, 128, 256]
lr = 1e-2
epochs = 500
loss_fn = nn.MSELoss()

mlp_train_mse, mlp_val_mse = [], []
for hidden_dim in hidden_dims:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(2, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Train
    for epoch in range(epochs):
        loss = loss_fn(model(X_train_t), y_train_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad(): # Evaluation
        mlp_train_mse.append(loss_fn(model(X_train_t), y_train_t).item())
        mlp_val_mse.append(loss_fn(model(X_val_t), y_val_t).item())
    # print(f"hidden_dim = {hidden_dim}: train MSE = {mlp_train_mse[-1]:.4f}, val MSE = {mlp_val_mse[-1]:.4f}")

    # Keep the best model
    if mlp_val_mse[-1] == min(mlp_val_mse):
        best_model = model

best_j = np.argmin(mlp_val_mse)
print(f"MLP best hidden_dim = {hidden_dims[best_j]}, val MSE = {mlp_val_mse[best_j]:.4f}")

plot_sweep(hidden_dims, mlp_train_mse, mlp_val_mse, hidden_dims[best_j],
           "hidden layer size", "MLP train vs. validation MSE", log2_x=True)


# Comparison and visualization
print(f"Best RKS val MSE = {rks_val_mse[best_i]:.4f} (sigma = {sigmas[best_i]:.3g})")
print(f"Best MLP val MSE = {mlp_val_mse[best_j]:.4f} (hidden_dim = {hidden_dims[best_j]})")

# Test predictions (test.csv only has x1, x2)
X_test = test[["x1", "x2"]].to_numpy()
rks_test_pred = rks_features(X_test, best_W, best_b) @ best_w + best_y_mean
with torch.no_grad():
    mlp_test_pred = best_model(torch.tensor(X_test, dtype=torch.float32)).numpy().flatten()

pd.DataFrame({"y": rks_test_pred}).to_csv(folder / "rks_test_predictions.csv", index=False)
pd.DataFrame({"y": mlp_test_pred}).to_csv(folder / "mlp_test_predictions.csv", index=False)
print("Saved rks_test_predictions.csv and mlp_test_predictions.csv")

# Fitted functions on a grid over [-3, 3] x [-3, 3]
g = np.linspace(-3, 3, 100)
G1, G2 = np.meshgrid(g, g)
X_grid = np.column_stack([G1.ravel(), G2.ravel()])  # (10000, 2)

rks_grid = rks_features(X_grid, best_W, best_b) @ best_w + best_y_mean
with torch.no_grad():
    mlp_grid = best_model(torch.tensor(X_grid, dtype=torch.float32)).numpy().flatten()

levels = np.linspace(y_train.min(), y_train.max(), 30)  # same color scale for all 3 plots

plt.figure(figsize=(15, 4))
plt.subplot(1, 3, 1)
plt.tricontourf(X_train[:, 0], X_train[:, 1], y_train, levels=levels, extend="both")
plt.colorbar()
plt.title("Training data")
plt.xlabel("x1")
plt.ylabel("x2")
plt.subplot(1, 3, 2)
plt.contourf(G1, G2, rks_grid.reshape(G1.shape), levels=levels, extend="both")
plt.colorbar()
plt.title(f"RKS fit (sigma = {sigmas[best_i]:.3g})")
plt.xlabel("x1")
plt.ylabel("x2")
plt.subplot(1, 3, 3)
plt.contourf(G1, G2, mlp_grid.reshape(G1.shape), levels=levels, extend="both")
plt.colorbar()
plt.title(f"MLP fit (hidden_dim = {hidden_dims[best_j]})")
plt.xlabel("x1")
plt.ylabel("x2")
plt.tight_layout()
plt.show()

# For random kitchen sinks (RKS), the best sigma is 3.42 with validation MSE 0.0366;
# for the MLP, the best hidden dimension is 128 with validation MSE 0.0379.
# I predict RKS will perform slightly better, or about the same. The underlying function
# looks smooth, which suits RKS's smooth sin/cos features, while the ReLU MLP builds the
# surface from piecewise-linear pieces. RKS is also solved exactly in closed form, whereas
# the MLP depends on gradient-based training. But the difference on the validation data is small 
# (about 3%), so the two should be close on the test set.
#
# Comparing the fitted surfaces with the raw data (y as a function of x1 and x2), all three
# plots are very similar: a local minimum around (x1, x2) = (-1.5, 0), high ridges at the top
# and bottom edges, and a saddle between the basin and the weaker low region on the right.
# The RKS and MLP surfaces are smoother than the raw data, because both models average out
# the noise instead of fitting it. The MLP is slightly more angular than RKS, which is
# consistent with its piecewise-linear ReLU units.
