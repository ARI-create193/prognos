from fastapi import FastAPI, HTTPException
from common import LIMIT, RANGE, W, ask_models, keep, load_data

app = FastAPI(title="Prognos API")
_, scaled = load_data()

@app.get("/")
def home():
    return {"message": "Prognos API is running"}

@app.get("/predict/{unit}")
def predict(unit: int):
    engine = scaled[scaled["unit"] == unit]
    if engine.empty:
        raise HTTPException(status_code=404, detail=f"Engine {unit} not found")
    guess = sum(ask_models(engine[keep].values[-W:])) / 3
    return {
        "engine": unit,
        "flights_left": round(guess),
        "low": round(max(guess - RANGE, 0)),
        "high": round(min(guess + RANGE, 125)),
        "advice": "Repair now" if guess <= LIMIT else "Keep flying",
    }