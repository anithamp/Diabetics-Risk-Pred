import pandas as pd

results = {
    "Model": ["ANN", "CNN-1D", "LSTM"],
    "Accuracy": [0.71, 0.68, 0.59],
    "Recall": [0.58, 0.54, 0.35],
    "AUC": [0.80, 0.80, 0.65]
}

df = pd.DataFrame(results)
print("\n=== Final Model Comparison ===\n")
print(df)
