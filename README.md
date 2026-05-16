# 🔥 Calories Burned Predictor

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CPU-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit&logoColor=white)

A beautiful, glassmorphic web application that predicts the number of calories burned during exercise using Machine Learning. 

**🔴 Live Demo:** [https://caloriesburnt-prediction-app.streamlit.app/](https://caloriesburnt-prediction-app.streamlit.app/)

---

## 🌟 About the Project

This project leverages a trained Artificial Neural Network (built with TensorFlow/Keras) to estimate calories burned based on physiological and exercise-specific parameters. 

It features a **modern, responsive Glassmorphic UI** built entirely with Streamlit and Custom CSS, ensuring all inputs and outputs fit perfectly on a single screen without the need for scrolling.

### ✨ Features
- **Instant Predictions:** Get real-time calorie burn estimates.
- **Glassmorphic Design:** A sleek, dark-themed UI with frosted glass effects.
- **7 Input Parameters:**
  - Gender (Male/Female)
  - Age
  - Height (cm)
  - Weight (kg)
  - Duration (min)
  - Heart Rate (bpm)
  - Body Temperature (°C)

---

## 🛠️ Technology Stack
- **Frontend/UI:** [Streamlit](https://streamlit.io/) with Custom Vanilla CSS
- **Machine Learning:** TensorFlow/Keras (Sequential Neural Network)
- **Data Preprocessing:** Scikit-Learn (StandardScaler)
- **Data Manipulation:** Pandas & NumPy
- **Deployment:** Streamlit Community Cloud

---

## 🚀 How to Run Locally

If you want to run this application on your local machine, follow these steps:

1. **Clone the repository**
   ```bash
   git clone https://github.com/devikavn22/calories-burned-prediction-.git
   cd calories-burned-prediction-
   ```

2. **Create a Virtual Environment (Optional but recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**
   ```bash
   streamlit run app.py
   ```

---
*Created by Devika.*
