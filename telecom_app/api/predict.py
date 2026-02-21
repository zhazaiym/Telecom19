from fastapi import APIRouter
from pydantic import BaseModel
import joblib
import numpy as np

scaler = joblib.load("scaler (10).pkl")   # scaler 3 фича күтөт
model = joblib.load("model (3).pkl")

telecom_predicts = APIRouter(prefix="/telecom_predict", tags=["Telecom"])


class TelecomPredictSchema(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


gender = ["Male"]
Partner = ["Yes"]
Dependents = ["Yes"]
PhoneService = ["Yes"]
MultipleLines = ["No phone service", "Yes"]
InternetService = ["Fiber optic", "No"]
OnlineSecurity = ["No internet service", "Yes"]
OnlineBackup = ["No internet service", "Yes"]
DeviceProtection = ["No internet service", "Yes"]
TechSupport = ["No internet service", "Yes"]
StreamingTV = ["No internet service", "Yes"]
StreamingMovies = ["No internet service", "Yes"]
Contract = ["One year", "Two year"]
PaperlessBilling = ["Yes"]
PaymentMethod = ["Credit card (automatic)", "Electronic check", "Mailed check"]


def one_hot(value: str, categories: list[str]) -> list[int]:
    return [1 if value == c else 0 for c in categories]


@telecom_predicts.post("/predict/", response_model=dict)
async def telecom_predict(telecom: TelecomPredictSchema):
    d = telecom.model_dump()

    # 1) scaler'ге 3 сандык фича гана
    num = np.array(
        [[float(d["tenure"]), float(d["MonthlyCharges"]), float(d["TotalCharges"])]],
        dtype=float
    )
    num_scaled = scaler.transform(num)[0].tolist()

    # 2) one-hot фичалар (масштабдабайбыз)
    cat = (
        one_hot(d["gender"], gender)
        + [int(d["SeniorCitizen"])]
        + one_hot(d["Partner"], Partner)
        + one_hot(d["Dependents"], Dependents)
        + one_hot(d["PhoneService"], PhoneService)
        + one_hot(d["MultipleLines"], MultipleLines)
        + one_hot(d["InternetService"], InternetService)
        + one_hot(d["OnlineSecurity"], OnlineSecurity)
        + one_hot(d["OnlineBackup"], OnlineBackup)
        + one_hot(d["DeviceProtection"], DeviceProtection)
        + one_hot(d["TechSupport"], TechSupport)
        + one_hot(d["StreamingTV"], StreamingTV)
        + one_hot(d["StreamingMovies"], StreamingMovies)
        + one_hot(d["Contract"], Contract)
        + one_hot(d["PaperlessBilling"], PaperlessBilling)
        + one_hot(d["PaymentMethod"], PaymentMethod)
    )

    # 3) модельге толук X: scaled(3) + cat(...)
    X = np.array([num_scaled + cat], dtype=float)

    proba = model.predict_proba(X)[0]
    probability = float(proba[1])
    label = "Yes" if probability > 0.5 else "No"

    return {"churn": label, "probability": round(probability, 2)}
