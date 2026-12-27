
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "final_model.joblib"

# Load trained Random Forest model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# Allowed Wikipedia articles
ALLOWED_ARTICLES = [
    "Artificial_intelligence",
    "Machine_learning",
    "Python_(programming_language)",
    "Internet",
    "Wikipedia",
    "Climate_change",
    "Renewable_energy",
    "Electric_vehicle",
    "SpaceX",
    "NASA",
    "Mars",
    "Moon",
    "Solar_energy",
    "Cryptocurrency",
    "Bitcoin",
    "World_War_II",
    "Albert_Einstein",
    "Computer",
    "Smartphone",
    "Social_media",
]


# Input validation
class PredictionInput(BaseModel):
    article_title: str

    views: float = Field(ge=0)
    baseline_28d: float = Field(gt=0)
    views_avg_3d: float = Field(ge=0)
    views_avg_7d: float = Field(ge=0)
    views_growth_ratio: float = Field(ge=0)

    day_of_week: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)

    hn_stories_24h: int = Field(ge=0)
    hn_stories_72h: int = Field(ge=0)

    @field_validator("article_title")
    @classmethod
    def validate_article(cls, value):
        if value not in ALLOWED_ARTICLES:
            raise ValueError("Select a supported Wikipedia article.")
        return value


# Create FastAPI application
app = FastAPI(
    title="The Internet's Memory API",
    description="Wikipedia attention spike prediction service",
    version="1.0.0"
)


# Allow React frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "The Internet's Memory API is running",
        "model": "Random Forest"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.get("/articles")
def get_articles():
    return {"articles": ALLOWED_ARTICLES}


@app.post("/predict")
def predict(data: PredictionInput):

    try:
        input_df = pd.DataFrame([data.model_dump()])

        probabilities = model.predict_proba(input_df)[0]

        spike_index = list(model.classes_).index(1)
        spike_probability = float(probabilities[spike_index])

        prediction = int(model.predict(input_df)[0])

        return {
            "article_title": data.article_title,
            "prediction": prediction,
            "result": (
                "Attention Spike Predicted"
                if prediction == 1
                else "No Attention Spike Predicted"
            ),
            "spike_probability": round(
                spike_probability * 100, 2
            ),
            "model": "Random Forest"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

@app.get("/analytics")
def get_analytics():
    try:
        data_path = (
            PROJECT_DIR
            / "data"
            / "processed"
            / "wikipedia_spike_analysis.csv"
        )

        df = pd.read_csv(data_path, parse_dates=["date"])

        valid = df.dropna(
            subset=["attention_spike_next_7d"]
        )

        daily = (
            df.groupby("date")["views"]
            .sum()
            .reset_index()
        )

        articles = (
            valid.groupby("article_title")[
                "attention_spike_next_7d"
            ]
            .sum()
            .sort_values(ascending=False)
        )

        return {
            "total_articles": int(df["article_title"].nunique()),
            "total_records": int(len(df)),
            "spike_cases": int(valid["attention_spike_next_7d"].sum()),
            "normal_cases": int(
                (valid["attention_spike_next_7d"] == 0).sum()
            ),
            "daily_views": [
                {
                    "date": row.date.strftime("%Y-%m-%d"),
                    "views": int(row.views)
                }
                for row in daily.itertuples()
            ],
            "article_spikes": [
                {
                    "article": article,
                    "spikes": int(count)
                }
                for article, count in articles.items()
            ]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Analytics failed: {str(error)}"
        )
