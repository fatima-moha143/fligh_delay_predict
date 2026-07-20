# ==========================================
# app.py
# Flight Delay Prediction Website
# ==========================================

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import joblib

from utils import prepare_features_from_raw



# Create App

app = FastAPI(
    title="Flight Delay Prediction",
    version="1.0"
)



# Static CSS

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)



# HTML Templates

templates = Jinja2Templates(
    directory="templates"
)



# ==========================================
# Load Models
# ==========================================

BEST_MODEL = joblib.load(
    "models/best_model.joblib"
)


LOGISTIC_MODEL = joblib.load(
    "models/logistic_model.joblib"
)


RF_MODEL = joblib.load(
    "models/random_forest_model.joblib"
)


GB_MODEL = joblib.load(
    "models/gradient_boosting_model.joblib"
)




# ==========================================
# Home Page
# ==========================================

@app.get("/", response_class=HTMLResponse)
def home(request: Request):

    return templates.TemplateResponse(

        request=request,

        name="index.html",

        context={

            "logistic_prediction": "",
            "random_prediction": "",
            "gradient_prediction": "",

            "best_model": "",
            "final_prediction": "",
            "probability": ""

        }
    )




# ==========================================
# Prediction
# ==========================================

@app.post("/predict", response_class=HTMLResponse)
def predict(

    request: Request,

    Flight: float = Form(...),
    Time: float = Form(...),
    Length: float = Form(...),

    Airline: str = Form(...),
    AirportFrom: str = Form(...),
    AirportTo: str = Form(...),

    DayOfWeek: int = Form(...)

):


    data = {


        "Flight": Flight,

        "Time": Time,

        "Length": Length,


        "Airline": Airline,

        "AirportFrom": AirportFrom,

        "AirportTo": AirportTo,


        "DayOfWeek": DayOfWeek

    }



    # Prepare input

    X = prepare_features_from_raw(data)



    # ===============================
    # Three Model Predictions
    # ===============================


    lr_pred = int(
        LOGISTIC_MODEL.predict(X)[0]
    )


    rf_pred = int(
        RF_MODEL.predict(X)[0]
    )


    gb_pred = int(
        GB_MODEL.predict(X)[0]
    )



    # Best Model Prediction

    best_pred = int(
        BEST_MODEL.predict(X)[0]
    )



    # Confidence

    confidence = 0


    if hasattr(BEST_MODEL, "predict_proba"):

        confidence = float(

            BEST_MODEL.predict_proba(X)[0][best_pred]

        )




    # Convert labels

    def label(value):

        if value == 1:

            return "Delayed"

        else:

            return "On-Time"




    return templates.TemplateResponse(

        request=request,

        name="index.html",

        context={


            "logistic_prediction":
                label(lr_pred),



            "random_prediction":
                label(rf_pred),



            "gradient_prediction":
                label(gb_pred),



            "best_model":
                type(BEST_MODEL).__name__,



            "final_prediction":
                label(best_pred),



            "probability":
                round(confidence * 100, 2)


        }

    )




# ==========================================
# Run
# ==========================================

if __name__ == "__main__":

    import uvicorn


    uvicorn.run(

        app,

        host="0.0.0.0",

        port=8000

    )