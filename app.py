from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load the trained model architecture
model_stuff = joblib.load('model.pkl')
model = model_stuff['model']
scaler = model_stuff['scaler']
model_name = model_stuff['model_name']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_page')
def predict_page():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Extract inputs from form and convert to appropriate float/int types
            input_features = [
                float(request.form['age']),
                int(request.form['sex']),
                int(request.form['cp']),
                float(request.form['trestbps']),
                float(request.form['chol']),
                int(request.form['fbs']),
                int(request.form['restecg']),
                float(request.form['thalach']),
                int(request.form['exang']),
                float(request.form['oldpeak']),
                int(request.form['slope']),
                int(request.form['ca']),
                int(request.form['thal'])
            ]
            
            # Convert list to numpy array for prediction
            final_features = [np.array(input_features)]
            
            # Apply scaling ONLY if the saved best model is Logistic Regression
            if model_name == "Logistic Regression":
                final_features = scaler.transform(final_features)
            
            # Run prediction and fetch confidence probabilities
            prediction = model.predict(final_features)[0]
            probabilities = model.predict_proba(final_features)[0]
            confidence = round(probabilities[prediction] * 100, 2)
            
            # Determine health suggestions based on output
            suggestions = []
            if prediction == 1:
                result_text = "Heart Disease Detected"
                suggestions = [
                    "Schedule an appointment with a cardiologist as soon as possible.",
                    "Reduce your intake of sodium, saturated fats, and processed sugars.",
                    "Incorporate light activities like walking into your day, if permitted by a doctor.",
                    "Monitor your blood pressure and cholesterol tracking closely."
                ]
            else:
                result_text = "No Heart Disease Detected"
                suggestions = [
                    "Continue maintaining a well-balanced, high-fiber diet.",
                    "Engage in at least 150 minutes of moderate aerobic exercise weekly.",
                    "Manage your daily stress environments through mindfulness or hobby outlets.",
                    "Keep up with annual medical checkups to monitor trends."
                ]
                
            return render_template('result.html', 
                                   prediction_text=result_text, 
                                   confidence=confidence, 
                                   suggestions=suggestions,
                                   model_used=model_name)
        except Exception as e:
            return f"An error occurred while processing inputs: {str(e)}. Please verify form data types."

if __name__ == "__main__":
    app.run(debug=True)