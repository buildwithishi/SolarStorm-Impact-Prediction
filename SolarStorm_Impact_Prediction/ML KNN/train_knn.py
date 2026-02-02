#KNN Implementation
import numpy as np
import pandas as pd
from knn_model import KNNClassifier


# Load and preprocess the dataset
df = pd.read_csv("solar_storm_impact_dataset.csv")
df = df.drop(['event_id', 'event_date'], axis=1)
flare_mapping = {'C': 0, 'M': 1, 'X': 2}
df['solar_flare_class'] = df['solar_flare_class'].map(flare_mapping)

X = df.drop('power_grid_disruption', axis=1).to_numpy(dtype=float)
y = df['power_grid_disruption'].to_numpy(dtype=int)
X = (X - X.mean(axis=0)) / X.std(axis=0)

def train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    idx = np.arange(X.shape[0])
    np.random.shuffle(idx)
    split = int(X.shape[0] * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

X_train, X_test, y_train, y_test = train_test_split(X, y)

class KNNClassifier:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict_one(self, x):
        dists = np.linalg.norm(self.X_train - x, axis=1)
        idxs = np.argpartition(dists, self.k)[:self.k]
        return np.bincount(self.y_train[idxs]).argmax()

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

# Find the best k
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
accuracy_scores = []

for k in k_values:
    knn_temp = KNNClassifier(k=k)
    knn_temp.fit(X_train, y_train)
    y_pred_temp = knn_temp.predict(X_test)
    accuracy_temp = np.mean(y_pred_temp == y_test)
    accuracy_scores.append(accuracy_temp)
    print(f"Test Accuracy for k={k}: {accuracy_temp}")

best_k_index = np.argmax(accuracy_scores)
best_k = k_values[best_k_index]
print(f"\nBest k value: {best_k} with accuracy: {accuracy_scores[best_k_index]}")

# Train and test with the best k
knn = KNNClassifier(k=best_k)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
accuracy = np.mean(y_pred == y_test)
print("Test Accuracy with best k:", accuracy)

import pickle

# Save model and scaler
model_data = {
    "knn": knn,
    "X_mean": X.mean(axis=0),
    "X_std": X.std(axis=0)
}

with open("knn_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

scaler = {"mean": X.mean(axis=0), "std": X.std(axis=0)}
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Model and scaler files saved successfully!")
