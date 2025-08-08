import pandas as pd
from fastapi import FastAPI, HTTPException
from typing import List
from app.loader import load_pipeline
from app.schemas import PredictRequest, PredictResponse, PredictResponseItem

app = FastAPI(
    title="HR Attrition API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)


pipeline, model_name = load_pipeline()


FEATURES = [
    "Age","BusinessTravel","DailyRate","Department","DistanceFromHome","Education",
    "EducationField","EnvironmentSatisfaction","Gender","HourlyRate","JobInvolvement",
    "JobLevel","JobRole","JobSatisfaction","MaritalStatus","MonthlyIncome","MonthlyRate",
    "NumCompaniesWorked","OverTime","PercentSalaryHike","PerformanceRating",
    "RelationshipSatisfaction","StockOptionLevel","TotalWorkingYears",
    "TrainingTimesLastYear","WorkLifeBalance","YearsAtCompany","YearsInCurrentRole",
    "YearsSinceLastPromotion","YearsWithCurrManager"
]

def align_dataframe(items):
    import pandas as pd, numpy as np
    df = pd.DataFrame(items)
    for col in FEATURES:
        if col not in df.columns:
            df[col] = np.nan  # default if missing
    df = df[FEATURES]
    return df

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/version")
def version():
    return {"model_name": model_name}

@app.get("/schema")
def schema():
    return {
        "features": FEATURES,
        "target": "Attrition",   # for documentation only; not required in input
        "note": "Send JSON with keys exactly as in 'features'. Missing keys will be filled with NaN."
    }



@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, threshold: float = 0.5):
    if not req.items:
        raise HTTPException(status_code=400, detail="Empty payload")

    df = align_dataframe([x.root for x in req.items])

    try:
        proba = pipeline.predict_proba(df)[:, 1]
        preds = (proba >= threshold).astype(int)
    except AttributeError:
        # fallback if model has no predict_proba
        if hasattr(pipeline, "decision_function"):
            from sklearn.preprocessing import MinMaxScaler
            scores = pipeline.decision_function(df).reshape(-1, 1)
            proba = MinMaxScaler().fit_transform(scores).ravel()
            preds = (proba >= threshold).astype(int)
        else:
            preds = pipeline.predict(df)
            proba = preds.astype(float)

    results: List[PredictResponseItem] = [
        PredictResponseItem(label=int(p), prob=float(r)) for p, r in zip(preds, proba)
    ]
    return PredictResponse(model_name=model_name, n_items=len(results), results=results)
