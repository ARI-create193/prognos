# Prognos: Jet Engine Failure Prediction

Prognos predicts how many flights a jet engine has left before it needs repair (its Remaining Useful Life, or RUL), using NASA's C-MAPSS turbofan data.

**Live app:** https://prognos-engine.streamlit.app/

**Demo video:** [Watch the 47-second demo](prognos.mp4)

![Home page](images/home.png)

![Live Feed](images/live_feed.png)

![3D Engine](images/engine_3d.png)

## Highlights

- 7 models compared, from Linear Regression to a Transformer ensemble
- Best test error: 13.92 flights (RMSE) on FD001, 33% lower than Linear Regression
- Most accurate when it matters: 4.65 flights error on engines with 30 or fewer flights left
- Tested on all 4 NASA datasets (FD001 to FD004)
- Every prediction has a range of ±23 flights, which held the true answer 92% of the time
- Repair rule cut cost by 42% in a simulation
- 10-page Streamlit app, a FastAPI service and a Docker image

## Dataset

C-MAPSS is a NASA simulation of jet engines that run until they fail.

| Dataset | Flight conditions | Fault types |
|---|---|---|
| FD001 | 1 | 1 |
| FD002 | 6 | 1 |
| FD003 | 1 | 2 |
| FD004 | 6 | 2 |

## Method

1. Removed flat sensors and kept 14 useful ones
2. Capped RUL at 125 flights, because a healthy engine shows no wear yet
3. Normalized FD002 and FD004 separately for each flight condition
4. Gave the deep models the last 30 flights of each engine
5. Averaged CNN, LSTM and Transformer to make the ensemble

## Results: our models (FD001)

| Model | Test RMSE (flights) |
|---|---|
| Linear Regression | 20.75 |
| Random Forest | 18.99 |
| LightGBM | 18.63 |
| CNN | 15.99 |
| LSTM | 15.81 |
| Transformer | 14.06 |
| **Ensemble** | **13.92** |

RMSE is the typical size of the mistake. Lower is better.

## Results: by zone (FD001 ensemble)

| Zone | Engines | Test RMSE (flights) |
|---|---|---|
| **Danger (0 to 30 flights left)** | 25 | **4.65** |
| Middle (31 to 80) | 20 | 20.02 |
| Healthy (81 or more) | 55 | 14.02 |

Prognos is most accurate close to failure and weakest in the middle, where wear is only starting to show. Run `python check_danger.py` to get these numbers.

## Results: compared with research papers

| Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| CNN, Babu et al. 2016 [2] | 18.45 | 30.29 | 19.82 | 29.16 |
| LSTM, Zheng et al. 2017 [3] | 16.14 | 24.49 | 16.18 | 28.17 |
| Deep CNN, Li et al. 2018 [4] | **12.61** | 22.36 | **12.64** | 23.31 |
| **Prognos ensemble** | 13.92 | **14.26** | 14.98 | **15.46** |

- Lower error than [2] and [3] on all 4 datasets
- Lower error than [4] on FD002 and FD004, but higher on FD001 and FD003

**Note:** we capped the test RUL at 125 flights. The papers may use a different cap or none, so this is not an exact match. The effect can be large on FD002 and FD004.

## From prediction to decision

- **Range:** conformal prediction gives ±23 flights
- **Rule:** repair when the prediction is 28 flights or less
- **Cost:** $2.56M, compared with $4.41M for a fixed repair at 150 flights, with no failures

This was simulated on 20 validation engines with example costs: $100K for a planned repair, $1M for a failure and $1K for each wasted flight. The rule was chosen on the same 20 engines, so real savings may be lower.

- **Why this answer:** SHAP shows which sensors mattered. It runs on a LightGBM copy of the ensemble (R² 0.92)

## The app

Home, Fleet, Costs, Planner, Live Feed, Upload, Report, Engine Twin, 3D Engine and About.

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

## Limits

- The data is simulated, not from real aircraft
- The app and API use the FD001 models only

## Built with

Python, PyTorch, LightGBM, scikit-learn, SHAP, MLflow, Streamlit, FastAPI, Docker

## References

1. A. Saxena, K. Goebel, D. Simon, N. Eklund. Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation. PHM 2008. (dataset)
2. G. S. Babu, P. Zhao, X.-L. Li. Deep Convolutional Neural Network Based Regression Approach for Estimation of Remaining Useful Life. DASFAA 2016.
3. S. Zheng, K. Ristovski, A. Farahat, C. Gupta. Long Short-Term Memory Network for Remaining Useful Life Estimation. IEEE ICPHM 2017.
4. X. Li, Q. Ding, J.-Q. Sun. Remaining Useful Life Estimation in Prognostics Using Deep Convolution Neural Networks. Reliability Engineering & System Safety 172, 2018.
