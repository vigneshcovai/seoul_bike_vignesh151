from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Bike Rental Prediction API")

model = joblib.load("model.pkl")

class BikeInput(BaseModel):
    Hour : int
    Temperature: float
    Humidity: float
    Windspeed: float
    Visibility: int
    Dew_point_temperature: float
    Solar_radiation: float
    Rainfall: int   
    Season : str
    Holiday: int
    Functioning_Day: int

@app.post("/predict")
def predict(data: BikeInput):
    input_df = pd.DataFrame([{
        "Hour": data.Hour,
        "Temperature": data.Temperature,
        "Humidity": data.Humidity,
        "Wind speed": data.Windspeed,
        "Visibility": data.Visibility,
        "Dew point temperature": data.Dew_point_temperature,
        "Solar Radiation": data.Solar_radiation,
        "Rainfall": data.Rainfall,
        "Seasons": data.Season,
        "Holiday": data.Holiday,
        "Functioning Day": data.Functioning_Day
    }])
    
    # Make prediction
    prediction = model.predict(input_df)
    
    return {"predicted_bike_rental_count": float(prediction[0])}