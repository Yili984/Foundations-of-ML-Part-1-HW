import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from pathlib import Path

# Gradient boost on dset0-1
df = pd.read_csv(Path(__file__).parent / "dset0-1.csv", header=None)
X = df.iloc[:, 1:]
y = df.iloc[:, 0].astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
    ) # Stratify keeps the proportion of 0/1 as the test set

print(f"{'num of trees':>12} | {'train acc':>9} | {'test acc':>8}") 
# :>12: pad it to 12 characters wide, right-aligned, so the columns line up.
for n in [1, 10, 100, 300, 1000]:
    m = GradientBoostingClassifier(n_estimators=n, random_state=0)
    m.fit(X_tr, y_tr)
    print(f"{n:>12} | {m.score(X_tr, y_tr):>9.4f} | {m.score(X_te, y_te):>8.4f}")
# I observed that after certain number of trees (100 in this case), the test accuracies seem to improve little/stay flat.


# Gradient boost on dset1-1
df = pd.read_csv(Path(__file__).parent / "dset1-1.csv", header=None)
y = df[0].astype(int)
X = df.drop(columns=0)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

print()
print(f"{'num of trees':>12} | {'train acc':>9} | {'test acc':>8}")
print("-" * 36)
for n in [1, 10, 100, 300, 1000]:
    m = GradientBoostingClassifier(n_estimators=n, random_state=0)
    m.fit(X_tr, y_tr)
    print(f"{n:>12} | {m.score(X_tr, y_tr):>9.4f} | {m.score(X_te, y_te):>8.4f}")
# The model starts to perform well when the number of trees is 10, reaches the best test accuracy with 100 treees, 
# and additional trees do not improve test accuracy.

# dset1 reaches good test accuracy with far fewer trees than dset0 (10 vs. 100), so its
# structure is probably simpler: possibly a smoother decision boundary, less noise, or
# fewer informative features, so a few shallow trees already capture the signal.
# dset0 likely has a more complex or noisier relationship that needs more trees to learn.
