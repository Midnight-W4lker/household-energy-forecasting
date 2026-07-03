# Household Energy Consumption Forecasting

**Live project:** https://household-energy-forecasting-three.vercel.app

Forecast hourly household Global Active Power for the next 24 hours using ARIMA,
Prophet, and XGBoost under identical expanding-window backtests.

Implemented foundations:

- Explicit `%d/%m/%Y %H:%M:%S` parsing
- Hourly resampling requiring at least 45 valid minute readings
- Short-gap interpolation only
- Calendar, lag, and shifted rolling features
- Three chronological 24-hour evaluation folds
- Tests proving lag direction and train/test ordering

## Measured results

| Model | MAE | RMSE |
|---|---:|---:|
| XGBoost | **0.296** | **0.377** |
| Prophet | 0.454 | 0.561 |
| ARIMA | 0.575 | 0.679 |

XGBoost leads across three 24-hour expanding-window folds. ARIMA emitted optimization
warnings and is retained as a transparent baseline. The experiment uses the most
recent 180 days to keep all three model fits comparable and reproducible.
