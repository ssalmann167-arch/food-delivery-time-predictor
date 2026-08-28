from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and preprocessor
model = joblib.load("food_delivery_model.pkl")
preprocessor = joblib.load("food_delivery_preprocessor.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    distance = float(request.form["distance"])
    weather = request.form["weather"]
    traffic = request.form["traffic"]
    time_of_day = request.form["time_of_day"]
    vehicle = request.form["vehicle"]
    preparation_time = float(request.form["preparation_time"])
    experience = float(request.form["experience"])

    input_data = pd.DataFrame([{
        "Order_ID": 0,
        "Distance_km": distance,
        "Weather": weather,
        "Traffic_Level": traffic,
        "Time_of_Day": time_of_day,
        "Vehicle_Type": vehicle,
        "Preparation_Time_min": preparation_time,
        "Courier_Experience_yrs": experience
    }])

    # Apply the same preprocessing used during training
    input_encoded = preprocessor.transform(input_data)

    # Make prediction
    prediction = model.predict(input_encoded)[0]

    return render_template(
        "index.html",
        prediction=round(prediction, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)