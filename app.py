import numpy as np
from flask import Flask, request, render_template
import joblib   # use joblib if you saved with joblib

flask_app = Flask(__name__)
model = joblib.load("knn_model.pkl")   # change to pickle.load if you used pickle

@flask_app.route("/")
def Home():
    return render_template("index.html")

@flask_app.route("/predict", methods=["POST"])
def predict():
    float_features = [float(x) for x in request.form.values()]
    features = [np.array(float_features)]
    prediction = model.predict(features)
    return render_template("index.html", prediction_text=f"House Sale Price is: {prediction[0]}")

if __name__ == "__main__":
    flask_app.run(debug=True)
