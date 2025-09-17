# train_ames.py
import os
import random
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ---------------------------
# Configuration / hyperparams
# ---------------------------
CSV_PATH = "train.csv"   # path to train.csv
TARGET = "SalePrice"
N_FOLDS = 5
BATCH_SIZE = 64
NUM_EPOCHS = 120
LR = 1e-3
WEIGHT_DECAY = 1e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIDDEN_SIZES = [128,64]
PATIENCE = 12  # early stop patience (epochs without val-improve)

# ---------------------------
# Helper: simple NN model
# ---------------------------
class MLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_sizes=(256,128,64), dropout=0.4):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(1)

# ---------------------------
# Dataset wrapper
# ---------------------------
class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray = None):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32) if y is not None else None
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]

# ---------------------------
# Load data
# ---------------------------
df = pd.read_csv(CSV_PATH)
print("Loaded", df.shape)

# Save original index for OOF tracking
df_idx = df.index.values

# ---------------------------
# Basic preprocessing plan
# ---------------------------
# Separate target
y_raw = df[TARGET].values
y = np.log1p(y_raw)   # predict log1p target

# Drop the target from features
X_df = df.drop(columns=[TARGET])

# Identify numeric and categorical columns
numeric_cols = X_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X_df.select_dtypes(include=["object"]).columns.tolist()

print(f"Numeric: {len(numeric_cols)}, Cat: {len(cat_cols)}")

# If you want domain-specific ordinals (example), you can replace some cat columns with Ord encoder here.
# e.g. EXTERQUAL, KITCHENQUAL, etc. For simplicity we'll one-hot encode categoricals with low to medium cardinality.

# ---------------------------
# Build preprocessing pipeline
# ---------------------------
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, numeric_cols),
    ("cat", cat_pipeline, cat_cols)
], remainder="drop", sparse_threshold=0)  # force dense output to ease PyTorch usage

# Fit preprocessor on entire dataset (for KFold you should fit on train fold only — we'll refit inside loop)
preprocessor.fit(X_df)
X_all = preprocessor.transform(X_df)
print("Feature matrix shape after preprocessing:", X_all.shape)

# ---------------------------
# K-Fold cross-validation training
# ---------------------------
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

oof_preds = np.zeros(len(X_all))
models = []  # optionally keep last model per fold

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_all, y)):
    print(f"\nFold {fold+1}/{N_FOLDS}")
    X_train, X_val = X_all[tr_idx], X_all[val_idx]
    y_train, y_val = y[tr_idx], y[val_idx]

    # Build datasets/loaders
    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # Model
    model = MLPRegressor(input_dim=X_all.shape[1], hidden_sizes=HIDDEN_SIZES, dropout=0.1).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=6, factor=0.5)
    criterion = nn.MSELoss()

    best_val_rmse = 1e9
    best_epoch = -1
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        # train
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = np.mean(train_losses)

        # val
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                preds = model(xb).cpu().numpy()
                val_preds.append(preds)
                val_targets.append(yb.cpu().numpy())
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_rmse = mean_squared_error(np.expm1(val_targets), np.expm1(val_preds)) ** 0.5


        scheduler.step(val_rmse)

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | train_loss {train_loss:.5f} | val_rmse ${val_rmse:,.2f} | best ${best_val_rmse:,.2f} (ep {best_epoch})")

        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (no improvement in {PATIENCE} epochs).")
            break

    # restore best
    model.load_state_dict(best_state)
    models.append(model)

    # OOF preds for this fold (predict on val)
    model.eval()
    with torch.no_grad():
        val_tensor = torch.from_numpy(X_val.astype(np.float32)).to(DEVICE)
        fold_preds_log = model(val_tensor).cpu().numpy()
    oof_preds[val_idx] = np.expm1(fold_preds_log)  # store as original dollars

    print(f"Fold {fold+1} best val RMSE = ${best_val_rmse:,.2f}")

# ---------------------------
# Overall OOF score
# ---------------------------
oof_rmse = mean_squared_error(y_raw, oof_preds) ** 0.5
print(f"\nOOF RMSE on original scale: ${oof_rmse:,.2f}")

# ---------------------------
# Save the last model and preprocessor
# ---------------------------
import joblib
os.makedirs("artifacts", exist_ok=True)
joblib.dump(preprocessor, "artifacts/preprocessor.joblib")
torch.save(models[-1].state_dict(), "artifacts/last_model.pt")
print("Saved preprocessor and last model to artifacts/")

# ---------------------------
# Example: inference on new data (use same preprocessor)
# ---------------------------
def predict_on_df(df_new: pd.DataFrame):
    X_new = preprocessor.transform(df_new)
    model = MLPRegressor(input_dim=X_new.shape[1], hidden_sizes=HIDDEN_SIZES).to(DEVICE)
    model.load_state_dict(torch.load("artifacts/last_model.pt", map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        preds_log = model(torch.from_numpy(X_new.astype(np.float32)).to(DEVICE)).cpu().numpy()
    return np.expm1(preds_log)

# OPTIONAL: quick test on the training rows (should match oof roughly)
# preds_train = predict_on_df(X_df)
# print("Train quick-check RMSE:", mean_squared_error(y_raw, preds_train, squared=False))
import seaborn as sns
import matplotlib.pyplot as plt

# Example numeric feature we might have (adjust to your actual column names)
# If you don't have roof square footage, you could create one by approximation
# e.g., RoofArea = LotArea * RoofCoverageRatio (if you can define it).
# For demo let's assume you have: 'RoofMatl', 'RoofStyle', 'GrLivArea', 'SalePrice'

# Price per square foot of living area
df["price_per_sqft"] = df["SalePrice"] / df["GrLivArea"]
plt.figure(figsize=(6,4))
sns.histplot(df["price_per_sqft"], kde=True)
plt.title("Distribution of Price per Sq Ft (Living Area)")
plt.show()

plt.figure(figsize=(10,5))
sns.boxplot(data=df, x="RoofMatl", y="price_per_sqft")
plt.title("price_per_sqft distribution by Roof Material")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

#pool areas
#exterior
#roof
#garage
#porch
#kitchen
#bathroom
#basement
#lot slope/shape/contour
#year
#area stuff? zoning neighborhood quality etc

# ---------------------------
# Generate Kaggle submission
# ---------------------------
# 1. Load test data
test_df = pd.read_csv("test.csv")
print("Loaded test set:", test_df.shape)

# 2. Transform with the *already fitted* preprocessor
X_test = preprocessor.transform(test_df)

# 3. Predict using the ensemble of models from cross-validation
test_preds_list = []
for model in models:  # use all folds for a stronger prediction
    model.eval()
    with torch.no_grad():
        p = model(torch.from_numpy(X_test.astype(np.float32)).to(DEVICE)).cpu().numpy()
    test_preds_list.append(np.expm1(p))   # inverse of log1p
# average predictions across folds
test_preds = np.mean(test_preds_list, axis=0)

# 4. Create submission DataFrame
#    The competition’s sample_submission.csv typically expects columns: Id, SalePrice
submission = pd.DataFrame({
    "Id": test_df["Id"],       # use the Id column from test.csv
    "SalePrice": test_preds    # your predicted house prices
})

# 5. Save to CSV (no index!)
submission.to_csv("submission.csv", index=False)
print("Saved submission.csv with shape:", submission.shape)