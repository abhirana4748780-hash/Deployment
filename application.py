import pickle
from flask import Flask, request, render_template
import numpy as np

# ----------------------------------------------------------
# WSGI callable – Elastic Beanstalk uses "application"
# ----------------------------------------------------------
application = Flask(__name__)
app = application  # alias for local run


# ----------------------------------------------------------
# Load ML Model + Scaler
# ----------------------------------------------------------
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
standard_scaler = pickle.load(open('models/scaler.pkl', 'rb'))


# ----------------------------------------------------------
# Landing Page
# ----------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')


# ----------------------------------------------------------
# Prediction Form Page
# (Your index.html button uses /home)
# ----------------------------------------------------------
@app.route('/home')
def home_page():
    return render_template('home.html')


# ----------------------------------------------------------
# Prediction API Route
# ----------------------------------------------------------
@app.route('/predictdata', methods=['POST'])
def predict_datapoint():

    try:
        # Extract form values safely
        data = [
            float(request.form.get('Temperature')),
            float(request.form.get('RH')),
            float(request.form.get('Ws')),
            float(request.form.get('Rain')),
            float(request.form.get('FFMC')),
            float(request.form.get('DMC')),
            float(request.form.get('ISI')),
            float(request.form.get('Classes')),
            float(request.form.get('Region')),
        ]

        # Scale and Predict
        new_data_scaled = standard_scaler.transform([data])
        prediction = ridge_model.predict(new_data_scaled)[0]

        # Return prediction result
        return render_template('home.html', result=round(prediction, 2))

    except Exception as e:
        # If any error occurs (bad input, missing value)
        return render_template('home.html', 
            result=f"Error: {str(e)}. Please check your input values."
        )


# ----------------------------------------------------------
# Local Run (Not used on AWS)
# ----------------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

