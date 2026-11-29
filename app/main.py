"""
FastAPI entrypoint for Vercel deployment.
Vercel expects a top-level `app` variable (ASGI app).
"""
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

# -----------------------------
# Load Model
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "gradient_boosting_model.pkl"
model = joblib.load(MODEL_PATH)

# Categorical values passed directly to pipeline (ColumnTransformer handles encoding)
VALID_MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VALID_VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]

# -----------------------------
# FastAPI App (Vercel entrypoint)
# -----------------------------
app = FastAPI(title="Online Shopper Intent Radar")

# Templates
TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# -----------------------------
# Routes
# -----------------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    product_related: int = Form(...),
    product_duration: float = Form(...),
    bounce_rate: float = Form(...),
    exit_rate: float = Form(...),
    page_values: float = Form(...),
    month: str = Form(...),
    visitor: str = Form(...),
    weekend: bool = Form(...)
):
    # Build sample (match training features exactly - pass raw strings for categoricals)
    sample = pd.DataFrame({
        "Administrative": [2],
        "Administrative_Duration": [30],
        "Informational": [1],
        "Informational_Duration": [10],
        "ProductRelated": [product_related],
        "ProductRelated_Duration": [product_duration],
        "BounceRates": [bounce_rate],
        "ExitRates": [exit_rate],
        "PageValues": [page_values],
        "SpecialDay": [0],
        "Month": [month],  # raw string - pipeline handles OneHotEncoding
        "OperatingSystems": [2],
        "Browser": [2],
        "Region": [1],
        "TrafficType": [2],
        "VisitorType": [visitor],  # raw string - pipeline handles OneHotEncoding
        "Weekend": [weekend]  # bool - pipeline handles OneHotEncoding (drop='if_binary')
    })

    prob = model.predict_proba(sample)[0][1]
    pred = model.predict(sample)[0]

    return templates.TemplateResponse("index.html", {
        "request": request,
        "probability": f"{prob*100:.2f}%",
        "prediction": "Likely to Purchase" if pred else "Unlikely to Purchase",
        "is_purchase": bool(pred),
        "show_results": True
    })

# Vercel needs this for local dev
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)