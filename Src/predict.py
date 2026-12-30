import pickle
import numpy as np

# Load saved model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Example transaction (random values for demo)
sample_transaction = np.array([
    10000,  # Time
    0.5, -1.2, 0.3, -0.8, 1.1, -0.5, 0.6, -0.7,
    0.4, -0.3, 0.2, -0.1, 1.0, -1.5, 0.9,
    -0.4, 0.7, -0.2, 0.8, -1.0, 0.1,
    -0.6, 0.5, -0.9, 0.3, -0.8, 0.4,
    -0.2, 150.0
]).reshape(1, -1)

# Scale input
sample_scaled = scaler.transform(sample_transaction)

# Predict
prediction = model.predict(sample_scaled)

if prediction[0] == 0:
    print("✅ Normal Transaction")
else:
    print("🚨 Fraud Transaction")
