# Predicting the Subway Pulse

A supervised machine learning study of NYC subway overcrowding and structural fare evasion risk, built on MTA Open Data and NOAA climate feeds.

**Authors:** Sheetal Sood (ss21040), Ashley Tewari (ant5149)

## Overview

The NYC subway moves around three million riders every weekday across more than 400 station complexes. Two operational pain points cost the MTA an estimated **$700M annually**: station overcrowding and fare evasion. This project applies supervised ML to both problems.

The work is organized into three modules:

1. **IBX Cross-Borough Travel Analysis** — Identify Brooklyn–Queens origin-destination pairs that are forced into wasteful Manhattan detours, to quantify which routes the proposed Inter-Borough Express corridor would benefit most.
2. **Overcrowding Prediction** — Forecast next-hour station ridership (regression) and detect station-hour crush events (classification) at NYC's five busiest stations.
3. **Fare Evasion Risk Classification** — Predict whether a station's structural design puts it at elevated fare evasion risk, using engineered entrance, access, and ridership features across 693 stations.

---

## Headline Results

| Task | Best Model | Metric |
|---|---|---|
| Cross-borough trip clustering (IBX) | K-Means (K=3) | silhouette = 0.274 |
| Hourly ridership forecast (Times Square) | Random Forest | RMSE = 493.3 riders |
| Mean LSTM RMSE across top 5 stations | LSTM | RMSE = 940.8 riders |
| Crush event classification | XGBoost | F1 = 0.938, ROC-AUC = 0.996 |
| Fare evasion risk classification | XGBoost | CV F1 = 0.615 |

---

## Data Sources

| Dataset | Source | Coverage |
|---|---|---|
| Origin-Destination ridership estimates | MTA Open Data (`y2qv-fytt`) | 14,023 obs / 8,591 unique OD pairs |
| Hourly ridership by station × payment class | MTA Open Data (`5wq4-mkjj`) | ~1M rows, Jan–Apr 2025, 428 station complexes |
| Subway entrances and exits | MTA Open Data (`i9wp-a4ja`) | 2,120 entrances, 445 station complexes |
| Station and complex metadata | MTA Open Data (`5f5g-n3cz`) | 455 station complexes |
| Daily weather observations | NOAA GHCND (Central Park station) | 365 days, 2025 |

All data sources are public APIs requiring no authentication other than (optionally) a NOAA token for higher rate limits.

## How to Run

The notebook was developed and tested in Google Colab with a T4 GPU runtime.

1. Open `Predicting_the_Subway_Pulse.ipynb` in Google Colab
2. Set runtime → **T4 GPU** (required for the LSTM module; the rest runs on CPU)
3. Runtime → **Run all**
4. Total runtime: ~25 minutes end to end

Local execution is possible but requires installing TensorFlow with GPU support, which is non-trivial. The notebook installs `xgboost` and `geopandas` inline when needed.

### Dependencies

Python 3.10+ with:

```
pandas
numpy
scikit-learn
xgboost
tensorflow
matplotlib
seaborn
folium
geopandas
requests
tqdm
```


---

## Method Summary

A short version. See `methodology_cheatsheet.md` for full formulas and hyperparameters.

### Module 1 — IBX Clustering

- Joined OD ridership data to station metadata to attach borough labels to both endpoints
- Filtered to Brooklyn ↔ Queens trips only (9,323 unique OD pairs)
- Computed **Haversine distance** for the straight-line origin-to-destination distance
- Approximated subway route distance via **Manhattan-centroid routing**: `dist(origin → Manhattan) + dist(Manhattan → destination)`
- Defined **circuity ratio** = route distance ÷ straight-line distance as the key inefficiency metric
- Ran K-Means with K=3 on 7 standardized features after selecting K via silhouette analysis across K=2–9
- Benchmarked against random and geography-only clustering baselines

### Module 2 — Fare Evasion Classification

- Engineered 25 station-level features across four categories: entrance counts by type, access ratios (entry/exit/ADA/staffing), structural complexity (entrance diversity, geographic spread), and ridership context
- Built a proxy `high_evasion` target from `has_open_entrance` and `num_exit_only` via z-score averaging + rank-based 50/50 split
- **Excluded target-construction columns from features** (dynamic exclude list pulled from the target-building cell)
- Trained 5 models (Majority Class, Single-Feature LR, Logistic Regression, Random Forest, XGBoost) with stratified 75/25 split + 5-fold CV

### Module 3 — Overcrowding Prediction

- Selected the 5 busiest station complexes by total April 2025 ridership; designated **Times Square** as the focus station
- Built 16-feature input matrix: timestamp-based lags (t-1, t-2, t-3, t-24, t-168) with **missingness flags**, cyclic hour/day sine-cosine encodings, rush-hour and weekend indicators, 3-hour rolling stats, NOAA daily weather
- Applied a **dense-window filter** requiring 12-step LSTM input windows to span ≤18 real hours
- **Time-ordered 70/15/15 train/val/test split** to prevent temporal leakage
- Trained Linear AR (baseline), Random Forest (200 trees), and LSTM (2-layer 32→16 with dropout, batch norm, Huber loss, early stopping)
- Reframed as classification using per-station 85th-percentile crush thresholds; trained LR, RF, XGBoost with `_clf` variable naming to avoid clobbering the regression models

---

## Key Engineering Decisions

- **Time-ordered splits** for time-series tasks prevent temporal leakage (the model never sees future observations during training)
- **Timestamp-based lag derivation** rather than positional shifts handles the gaps in the API data correctly
- **Missingness flags** (`has_lag24`, `has_lag168`) let the model discount imputed values rather than treat them as real observations
- **Dense-window filter** on LSTM input sequences prevents the model from training on temporally-discontinuous windows that span multiple days
- **Dynamic target-indicator exclusion** in the fare evasion classifier prevents circular reasoning where the model recovers the proxy target from the columns used to construct it
- **Hard correlation-check assertions** in the train/test split cell raise an error if any feature has |corr| > 0.95 with the target — a safety net against future leakage bugs

---

## Limitations

- Fare evasion analysis uses a **proxy target** rather than ground-truth audit labels. The model captures structural opportunity for evasion, not observed behavior.
- Overcrowding analysis is restricted to the **top 5 busiest stations**; broader network effects are not modeled.
- LSTM models do not include **adjacent station features**, which could materially improve transfer-station predictions (e.g., Times Square). Network-aware architectures like CNN-BLSTM (Ma et al. 2019) are noted as future work.
- The IBX module uses **unsupervised K-Means**; a supervised reframing as binary high-detour classification would better fit the course's supervised-only scope.

---

## References

Three foundational papers informed this work:

- **Reddy, A. V., Kuhls, J., & Lu, A. (2011).** Measuring and Controlling Subway Fare Evasion. *Transportation Research Record* 2216, 85–99. *(NYCT's foundational fare evasion measurement methodology)*
- **Barabino, B., & Ventura, R. (2025).** Comparing econometric and machine learning models to fare evasion prediction. *Transportation Research Interdisciplinary Perspectives* 34, 101636. *(Explicitly proposes the classification reframing we adopt)*
- **Ma, X., Zhang, J., Du, B., Ding, C., & Sun, L. (2019).** Parallel Architecture of Convolutional Bi-Directional LSTM Neural Networks for Network-Wide Metro Ridership Prediction. *IEEE Transactions on Intelligent Transportation Systems* 20(6), 2278–2288. *(State-of-the-art network-wide ridership forecasting; finds transfer stations hardest to predict, matching our Times Square result)*

---
