from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler(1).pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract input values
    values = [float(x) for x in request.form.values()]
    features = np.array([values])
    scaled = scaler.transform(features)
    
    prediction = model.predict(scaled)[0]
    result = "Positive (Likely Diseased)" if prediction == 1 else "Negative (Healthy)"
    return render_template('index.html', prediction_text=f'Result: {result}')

if __name__ == "__main__":
    app.run(debug=True)
