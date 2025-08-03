import uvicorn
from fastapi import FastAPI
from  pydantic import BaseModel
import joblib
from pyexpat import features

diabet_app =FastAPI()

model = joblib.load('diabetes_model.job.pkl')
scaler =joblib.load('scaler.pkl')

class DiabetsSchema(BaseModel):
    Pregnancies: int
    Glucose:int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age:int

@diabet_app.post('/predict')
async def predict(diabets:DiabetsSchema):
    print(diabets)
    diabets_dict = diabets.dict()
    print(diabets_dict)

    features = list(diabets_dict.values())

    scaled = scaler.transform([features])

    pred = model.predict(scaled)[0]

    print(model.predict_proba(scaled))
    print(model.predict_proba(scaled)[0][1])

    prob = model.predict_proba(scaled)[0][1]

    return  {'approved': bool(pred), 'probability':round(prob,2)}



if __name__ == "__main__":
    uvicorn.run(diabet_app, host="127.0.0.1", port=8000)