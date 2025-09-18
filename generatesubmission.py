# generatesubmission.py
import pandas as pd
import torch
import numpy as np
from train_ames import train_and_return_models, DEVICE, HIDDEN_SIZES, MLPRegressor

def generatesubmission():
    # 1. Train (or load pre-trained if you want)
    models, preprocessor, _, _ = train_and_return_models()

    # 2. Load test set
    test_df = pd.read_csv("test.csv")

    # 3. Transform with the fitted preprocessor
    X_test = preprocessor.transform(test_df)

    # 4. Predict with all fold models and average
    preds_list = []
    for model in models:
        model.eval()
        with torch.no_grad():
            p = model(torch.from_numpy(X_test.astype(np.float32)).to(DEVICE)).cpu().numpy()
        preds_list.append(np.expm1(p))
    test_preds = np.mean(preds_list, axis=0)

    # 5. Save submission
    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "SalePrice": test_preds
    })
    submission.to_csv("submission.csv", index=False)
    print("Saved submission.csv with shape:", submission.shape)

if __name__ == "__main__":
    generatesubmission()