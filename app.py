from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle

# Create FastAPI app
app = FastAPI()

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Input schema
class InputData(BaseModel):

    age: int
    workclass: str
    fnlwgt: int
    education: str
    educational_num: int
    marital_status: str
    occupation: str
    relationship: str
    race: str
    gender: str
    capital_gain: int
    capital_loss: int
    hours_per_week: int
    native_country: str


# Home route
@app.get("/")
def home():

    return {
        "message": "Income Prediction API Running Successfully"
    }


# Prediction route
@app.post("/predict")
def predict(data: InputData):

    try:

        # Convert request to dictionary
        input_dict = data.model_dump()

        # Rename columns to match trained model
        input_dict["educational-num"] = input_dict.pop("educational_num")
        input_dict["marital-status"] = input_dict.pop("marital_status")
        input_dict["capital-gain"] = input_dict.pop("capital_gain")
        input_dict["capital-loss"] = input_dict.pop("capital_loss")
        input_dict["hours-per-week"] = input_dict.pop("hours_per_week")
        input_dict["native-country"] = input_dict.pop("native_country")

        # Create dataframe
        df = pd.DataFrame([input_dict])

        # Predict
        prediction = model.predict(df)

        # Convert numpy value to normal Python value
        prediction_value = prediction[0]

        if hasattr(prediction_value, "item"):
            prediction_value = prediction_value.item()

        return {
            "prediction": str(prediction_value)
        }

    except Exception as e:

        return {
            "error": str(e)
        }