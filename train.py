import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

import joblib

# -----------------------------------
# Load datasets
# -----------------------------------

calories = pd.read_csv("data/calories.csv")
exercise = pd.read_csv("data/exercise.csv")

# Merge datasets
df = exercise.merge(calories, on="User_ID")

print("Dataset Loaded Successfully")
print(df.head())

# -----------------------------------
# Encode Gender
# -----------------------------------

encoder = LabelEncoder()

df["Gender"] = encoder.fit_transform(df["Gender"])

# Male = 1
# Female = 0

# -----------------------------------
# Features and Target
# -----------------------------------

X = df.drop(["User_ID", "Calories"], axis=1)
y = df["Calories"]

# -----------------------------------
# Scale Features
# -----------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Save scaler
joblib.dump(scaler, "scaler.pkl")

# -----------------------------------
# Train/Test Split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# Build Neural Network
# -----------------------------------

model = Sequential([

    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),

    Dense(32, activation='relu'),

    Dense(16, activation='relu'),

    Dense(1)
])

# -----------------------------------
# Compile Model
# -----------------------------------

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# -----------------------------------
# Train Model
# -----------------------------------

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32
)

# -----------------------------------
# Evaluate Model
# -----------------------------------

loss, mae = model.evaluate(X_test, y_test)

print("\nModel Evaluation")
print("Loss:", loss)
print("MAE:", mae)

# -----------------------------------
# Save Model
# -----------------------------------

# model.save("calorie_model.h5")
model.save("calorie_model.keras")

print("\nModel Saved Successfully!")