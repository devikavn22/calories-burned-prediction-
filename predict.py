import numpy as np
import tensorflow as tf
import joblib

# -----------------------------------
# Load Model and Scaler
# -----------------------------------

model = tf.keras.models.load_model("calorie_model.keras")

scaler = joblib.load("scaler.pkl")

# -----------------------------------
# Example User Input
# -----------------------------------

# Gender:
# Male = 1
# Female = 0

sample_data = np.array([[
    1,      # Gender
    24,     # Age
    180,    # Height
    75,     # Weight
    45,     # Duration
    130,    # Heart Rate
    38.5    # Body Temperature
]])

# -----------------------------------
# Scale Input
# -----------------------------------

sample_scaled = scaler.transform(sample_data)

# -----------------------------------
# Predict
# -----------------------------------

prediction = model.predict(sample_scaled)

print("\nPredicted Calories Burned:")
print(prediction[0][0])