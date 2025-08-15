from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load('salary_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    years_experience = float(request.form['experience'])
    education_level = int(request.form['education'])  # assuming it's already encoded

    input_data = np.array([[years_experience, education_level]])
    prediction = model.predict(input_data)[0]

    return render_template('index.html', prediction_text=f'Predicted Salary: ₹{prediction:.2f}')

if __name__ == "__main__":
    app.run(debug=True)
