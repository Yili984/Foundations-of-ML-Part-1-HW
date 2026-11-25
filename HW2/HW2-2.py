import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score
import copy
from category_encoders import TargetEncoder
from pathlib import Path
from sklearn.linear_model import LinearRegression


df = pd.read_csv(Path(__file__).parent / "retail.csv")
# print(df.head())
X = df.iloc[:, 1:].astype("category")
y_raw = df.iloc[:, 0]
y = np.log(y_raw) # since Y is very heavy-tailed

print(df.nunique())  # unique values per column

# Train/val/test = 60/20/20
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=0)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=0)

encoder = TargetEncoder(cols=X)
X_train_encoded = encoder.fit_transform(X_train, y_train)
# Apply the encoding to validation and testing set
X_val_encoded = encoder.transform(X_val)
X_test_encoded = encoder.transform(X_test)


# Linear regression with RMSE
lin_reg = LinearRegression()
lin_reg.fit(X_train_encoded, y_train)
# Validation performance
y_pred = lin_reg.predict(X_test_encoded)
print(f"Logsitic regression test RMSE (after log transformation): {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")


# Neural Network
cols = ["StockCode", "CustomerID"]
 
 
def to_tensors(X, y):
    codes = np.stack([X[c].cat.codes.to_numpy() for c in cols], axis=1)
    return torch.tensor(codes, dtype=torch.long), torch.tensor(y.to_numpy(), dtype=torch.float32)
 
Xtr, ytr = to_tensors(X_train, y_train)
Xva, yva = to_tensors(X_val, y_val)
Xte, yte = to_tensors(X_test, y_test)
 
# Embedding
class EmbeddingNet(nn.Module):
    def __init__(self, n_stocks, n_customers, embedding_dim = 8):
        super().__init__()
        self.stock_embedding = nn.Embedding(
            n_stocks, embedding_dim
        )
        self.customer_embedding = nn.Embedding(
            n_customers, embedding_dim
        )     
        self.mlp = nn.Sequential(nn.Linear(2 * embedding_dim, 32), nn.ReLU(), nn.Linear(32, 1))
 
    def forward(self, x):
        stock_vector = self.stock_embedding(x[:, 0])
        customer_vector = self.customer_embedding(x[:, 1])
        combined = torch.cat([stock_vector, customer_vector], dim=1)
        return self.mlp(combined).squeeze(-1)
 
 
torch.manual_seed(0)
nn_model = EmbeddingNet(len(X["StockCode"].cat.categories), len(X["CustomerID"].cat.categories))
opt = torch.optim.Adam(nn_model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
 
# Train with early stopping on validation set
best_val, bad_epochs, patience = float("inf"), 0, 3
for epoch in range(50):
    nn_model.train()
    for idx in torch.randperm(len(ytr)).split(1024):
        opt.zero_grad()
        loss_fn(nn_model(Xtr[idx]), ytr[idx]).backward()
        opt.step()
 
    nn_model.eval()
    with torch.no_grad():
        val_loss = loss_fn(nn_model(Xva), yva).item()
    if val_loss < best_val:
        best_val, bad_epochs = val_loss, 0
        best_state = copy.deepcopy(nn_model.state_dict())
    else:
        bad_epochs += 1
        if bad_epochs == patience:
            break
 
nn_model.load_state_dict(best_state)
with torch.no_grad():
    y_pred_nn = nn_model(Xte).numpy()
print(f"Embedding neural network test RMSE (after log transformation): {np.sqrt(mean_squared_error(y_test, y_pred_nn)):.4f}")

# Compare embedding and target encoding
rmse_te = np.sqrt(mean_squared_error(y_test, y_pred))
rmse_nn = np.sqrt(mean_squared_error(y_test, y_pred_nn))

if rmse_nn < rmse_te:
    print(f"The embedding model did better (RMSE {rmse_nn:.4f} vs {rmse_te:.4f}).")
else:
    print(f"The target encoding model did better (RMSE {rmse_te:.4f} vs {rmse_nn:.4f}).")

# Combine target encoding and embedding
te_tr = torch.tensor(X_train_encoded[cols].to_numpy(), dtype=torch.float32)
te_va = torch.tensor(X_val_encoded[cols].to_numpy(), dtype=torch.float32)
te_te = torch.tensor(X_test_encoded[cols].to_numpy(), dtype=torch.float32)


class CombinedNet(nn.Module):
    def __init__(self, n_stocks, n_customers, embedding_dim=8):
        super().__init__()
        self.stock_embedding = nn.Embedding(n_stocks, embedding_dim)
        self.customer_embedding = nn.Embedding(n_customers, embedding_dim)
        # Input size: two embeddings plus 2 target-encoded numbers
        self.mlp = nn.Sequential(nn.Linear(2 * embedding_dim + 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x_codes, x_te):
        stock_vector = self.stock_embedding(x_codes[:, 0])
        customer_vector = self.customer_embedding(x_codes[:, 1])
        combined = torch.cat([stock_vector, customer_vector, x_te], dim=1)
        return self.mlp(combined).squeeze(-1)


torch.manual_seed(0)
combo_model = CombinedNet(len(X["StockCode"].cat.categories), len(X["CustomerID"].cat.categories))
opt = torch.optim.Adam(combo_model.parameters(), lr=1e-3)

# Training
best_val, bad_epochs, patience = float("inf"), 0, 3
for epoch in range(50):
    combo_model.train()
    for idx in torch.randperm(len(ytr)).split(1024):
        opt.zero_grad()
        loss_fn(combo_model(Xtr[idx], te_tr[idx]), ytr[idx]).backward()
        opt.step()

    combo_model.eval()
    with torch.no_grad():
        val_loss = loss_fn(combo_model(Xva, te_va), yva).item()
    if val_loss < best_val:
        best_val, bad_epochs = val_loss, 0
        best_state = copy.deepcopy(combo_model.state_dict())
    else:
        bad_epochs += 1
        if bad_epochs == patience:
            break

combo_model.load_state_dict(best_state)
with torch.no_grad():
    y_pred_combo = combo_model(Xte, te_te).numpy()
print(f"Combined model test RMSE (after log transformation): {np.sqrt(mean_squared_error(y_test, y_pred_combo)):.4f}")

rmse_combo = np.sqrt(mean_squared_error(y_test, y_pred_combo))

# Comparison among three models
if rmse_combo < rmse_te and rmse_combo < rmse_nn:
    print(f"The combined model did best (RMSE {rmse_combo:.4f} vs target encoding {rmse_te:.4f}, embedding {rmse_nn:.4f}).")
elif rmse_nn < rmse_te:
    print(f"The embedding model did best (RMSE {rmse_nn:.4f} vs target encoding {rmse_te:.4f}, combined {rmse_combo:.4f}).")
else:
    print(f"The target encoding model did best (RMSE {rmse_te:.4f} vs embedding {rmse_nn:.4f}, combined {rmse_combo:.4f}).")

"""
The embedding model did best (RMSE 0.6674), followed closely by the combined model (0.6695), with target encoding worst (0.7396). 
The embedding layer keeps each category distinct and converts each StockCode and CustomerID into a learned vector of continuous numbers 
that the model can train on. This lets the model learn how similar different products or customers are, and how they interact.
For the combined model, adding the target-encoded features didn’t improve the results. This is likely because each category’s 
average target is information the embeddings can already learn on their own, so the combined model performed about the same as the 
embedding model.

Target encoding performed worst because it reduces each category to a single number (its average target), which loses information, and 
the linear model can’t capture interactions between the two features. Target encoding may also tend to overfit on the training data: 
each training row’s encoding is computed using its own target value, so the feature looks more predictive during training than it 
actually is on new data.
"""