# Proactive Fraud Risk Assessment in UPI Transactions

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Active-brightgreen?style=for-the-badge)](https://proactive-fraud-risk-assessment-in-upi.onrender.com)

> **Live Deployment Link:** [https://proactive-fraud-risk-assessment-in-upi.onrender.com](https://proactive-fraud-risk-assessment-in-upi.onrender.com)

This project is a full-stack web application designed to detect and assess fraudulent transactions within India’s Unified Payments Interface (UPI) ecosystem. It combines a machine learning backend with a Flask web interface to analyze transaction inputs and provide proactive fraud risk assessments.

---

## About The Project

With the rapid growth of UPI digital payments, financial fraud patterns have become more sophisticated and dynamic. Traditional static rule-based systems often miss emerging fraud behavior. This application provides an interactive interface where users can submit transaction details and receive instant fraud risk predictions based on trained machine learning artifacts.

### Key Capabilities
- Submit UPI transaction details through a web interface.
- Preprocess and scale incoming features consistently using saved preprocessing artifacts.
- Predict fraud risk using a trained machine learning model and display results in the browser.

---

## Technology Stack

### Backend & Machine Learning
- **Python** – Core application and ML logic
- **Flask** – Web framework serving HTML templates and prediction routes
- **Gunicorn** – Production WSGI HTTP server used for deployment on Render
- **Pandas & NumPy** – Data manipulation and numerical array processing
- **Scikit-learn** – Data preprocessing (`StandardScaler`) and ML modeling
- **XGBoost** – Gradient boosting model for fraud classification and feature importance
- **TensorFlow / Keras** – Deep learning experimentation (e.g., CNN experiments)
- **Joblib / Pickle (`.pkl`)** – Persistence for trained model, scaler, and feature metadata

### Frontend & Visualization
- **HTML5, CSS3, JavaScript** – Web pages, styling, and client-side interactivity
- **Google Charts** – Interactive charts and visual summaries
- **Matplotlib & Seaborn** – Exploratory data analysis (EDA) and offline visualization

---

## Project Structure

```text
Proactive-Fraud-Risk-Assessment-in-UPI-Transactions/
├── app.py                  # Main Flask application & prediction routes
├── requirements.txt        # Python dependencies (including gunicorn)
├── feature_names.pkl       # Expected input feature names and ordering
├── project_model.pkl       # Serialized trained ML model
├── scaler.pkl              # Fitted feature scaler used during training
├── src/                    # Source modules / training & utility scripts
├── templates/              # HTML templates rendered by Flask
└── static/                 # CSS, JavaScript, and static assets
