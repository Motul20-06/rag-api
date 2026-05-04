from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle

app = FastAPI()

# Define input schema
class InputData(BaseModel):
    data: list

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.post("/predict")
def predict(input: InputData):
    arr = np.array(input.data).reshape(1, -1)
    prediction = model.predict(arr)
    return {"prediction": int(prediction[0])}