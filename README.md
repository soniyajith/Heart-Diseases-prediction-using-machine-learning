# Heart Disease Prediction Web App

This repository contains a Flask web application for predicting heart disease using a trained machine learning model. The app uses `heart.csv` dataset and supports model training and prediction through a browser interface.

## Features

- Train and compare multiple models: Logistic Regression, Decision Tree, Random Forest
- Save the best model and scaler to `model.pkl`
- Predict heart disease based on user-provided health attributes
- Display prediction results, confidence score, and health suggestions
- Includes exploratory visualizations saved to `static/`

## Files

- `app.py` - Flask application that loads the saved model and serves web pages
- `train.py` - Training script that loads data, trains models, and saves `model.pkl`
- `heart.csv` - Dataset used for model training
- `templates/` - HTML templates for the web interface
- `static/` - Styles, scripts, and generated charts
- `requirements.txt` - Python dependencies

## Setup

1. Create a virtual environment (recommended):

```bash
python -m venv venv
```

2. Activate the virtual environment:

- Windows PowerShell:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- Windows Command Prompt:
  ```cmd
  .\venv\Scripts\activate
  ```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

1. Train the model if `model.pkl` does not already exist:

```bash
python train.py
```

2. Start the Flask app:

```bash
python app.py
```

3. Open your browser and visit:

```
http://127.0.0.1:5000
```

## Notes

- The app is currently configured for development and uses Flask's built-in server.
- If the app is run with `python app.py`, it will start on `localhost` port `5000`.
- If you update or retrain the model, rerun `python train.py` to refresh `model.pkl`.
