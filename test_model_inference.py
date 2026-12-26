import mlflow
import pandas as pd


# Connect to MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")


# Model ID obtained from the MLflow Artifacts tab
model_id = "m-87179b8338b04a918a53accb63b2ecfd"

model_uri = f"models:/{model_id}"


# Load the trained model
print("Loading trained model...")

model = mlflow.pyfunc.load_model(model_uri)

print("Model loaded successfully!")


# Create a new house datapoint
# These values are manually specified, not copied from the dataset.

new_house = pd.DataFrame([{
    "MedInc": 8.3,
    "HouseAge": 30.0,
    "AveRooms": 6.0,
    "AveBedrms": 1.0,
    "Population": 1000.0,
    "AveOccup": 3.0,
    "Latitude": 37.8,
    "Longitude": -122.4
}])


# Make prediction
prediction = model.predict(new_house)


# Display results
print("\nNEW HOUSE DETAILS:")
print(new_house.to_string(index=False))

print("\nPREDICTION:")
print("Predicted house price:", prediction[0])
