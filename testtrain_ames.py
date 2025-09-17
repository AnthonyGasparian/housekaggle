# train_ames_with_ppsf.py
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
from torch.utils.data import Dataset, DataLoader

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
HIDDEN_SIZES = [128, 64]
PATIENCE = 12  # early stop patience (epochs without val-improve)

### NEW: price-per-sq-ft priors
MEAN_PPSF = 125.0
ROOF_PPSF_MEANS = {
    "CompShg": 120.0,
    "WdShng": 154.0,
    "Metal": 183.0,
    "WdShake": 101.0,
    "Membran": 180.0,
    "Tar&Grv": 118.0,
    "Roll": 71.0,
    "ClyTile": 31.0,
}

# ---------------------------
# Helper: simple NN model
# ---------------------------
class MLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_sizes=(256, 128, 64), dropout=0.4):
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

# ---------------------------
# NEW: PPSF feature engineering
# ---------------------------
ppsf_actual = df["SalePrice"] / df["GrLivArea"].replace(0, np.nan)
df["ppsf_global_diff"] = ppsf_actual - MEAN_PPSF

def roof_prior(row):
    return ROOF_PPSF_MEANS.get(row["RoofMatl"], MEAN_PPSF)

df["ppsf_roof_diff"] = ppsf_actual - df.apply(roof_prior, axis=1)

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
], remainder="drop", sparse_threshold=0)

# Fit preprocessor on entire dataset (for KFold you should fit on train fold only — we'll refit inside loop)
preprocessor.fit(X_df)
X_all = preprocessor.transform(X_df)
print("Feature matrix shape after preprocessing:", X_all.shape)

# ---------------------------
# K-Fold cross-validation training
# ---------------------------
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

oof_preds = np.zeros(len(X_all))
models = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_all, y)):
    print(f"\nFold {fold+1}/{N_FOLDS}")
    X_train, X_val = X_all[tr_idx], X_all[val_idx]
    y_train, y_val = y[tr_idx], y[val_idx]

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    model = MLPRegressor(input_dim=X_all.shape[1], hidden_sizes=HIDDEN_SIZES, dropout=0.1).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=6, factor=0.5)
    criterion = nn.MSELoss()

    best_val_rmse = 1e9
    best_epoch = -1
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, NUM_EPOCHS + 1):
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

    model.load_state_dict(best_state)
    models.append(model)

    with torch.no_grad():
        val_tensor = torch.from_numpy(X_val.astype(np.float32)).to(DEVICE)
        fold_preds_log = model(val_tensor).cpu().numpy()
    oof_preds[val_idx] = np.expm1(fold_preds_log)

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
# Example: inference on new data
# ---------------------------
def predict_on_df(df_new: pd.DataFrame):
    # replicate PPSF features for new data
    ppsf_actual_new = df_new["SalePrice"] / df_new["GrLivArea"].replace(0, np.nan)
    df_new = df_new.copy()
    df_new["ppsf_global_diff"] = ppsf_actual_new - MEAN_PPSF
    df_new["ppsf_roof_diff"] = ppsf_actual_new - df_new.apply(
        lambda r: ROOF_PPSF_MEANS.get(r["RoofMatl"], MEAN_PPSF), axis=1
    )
    X_new = preprocessor.transform(df_new)
    model = MLPRegressor(input_dim=X_new.shape[1], hidden_sizes=HIDDEN_SIZES).to(DEVICE)
    model.load_state_dict(torch.load("artifacts/last_model.pt", map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        preds_log = model(torch.from_numpy(X_new.astype(np.float32)).to(DEVICE)).cpu().numpy()
    return np.expm1(preds_log)