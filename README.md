# Prognos: Jet Engine Failure Prediction

Prognos predicts how many flights a jet engine has left before it needs repair, using NASA's CMAPSS turbofan data.

## Results

| Model | Test error (RMSE, flights) |
|---|---|
| Linear Regression | 20.75 |
| Random Forest | 18.99 |
| LightGBM | 18.63 |
| CNN | 15.99 |
| LSTM | 15.81 |
| Transformer | 14.06 |
| **Ensemble (CNN + LSTM + Transformer)** | **13.92** |

Measured on NASA's FD001 test engines. Lower is better.

The repair rule cut cost by 42% compared with a fixed repair at 150 flights. This was measured on 20 validation engines with example costs.

## What the app does

- Predicts flights left, with a range of ±23 flights
- Shows which sensors drove the answer (SHAP on a LightGBM copy of the ensemble)
- Plans repairs and compares costs
- Shows a live sensor feed and a 3D engine

## Run it

```
pip install -r requirements.txt
streamlit run Home.py
```

With Docker:

```
docker build -t prognos .
docker run -p 7860:7860 prognos
```

API:

```
python -m uvicorn api:app
```

## Built with

PyTorch, LightGBM, SHAP, Streamlit, FastAPI, Docker