"""Compare ARIMA, Prophet, and recursive XGBoost on identical 24-hour folds."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor
from src.features import load_hourly, supervised_features

ROOT=Path(__file__).resolve().parent; DATA=ROOT/'data'/'household_power_consumption.txt'
HORIZON=24; SEED=42

def xgb_recursive(train, horizon=24):
    table=supervised_features(train); X=table.drop(columns='y'); y=table.y
    model=XGBRegressor(n_estimators=450,max_depth=5,learning_rate=.04,subsample=.85,colsample_bytree=.85,objective='reg:squarederror',random_state=SEED,n_jobs=-1).fit(X,y)
    history=train.copy(); predictions=[]
    for _ in range(horizon):
        ts=history.index[-1]+pd.Timedelta(hours=1)
        row=pd.DataFrame(index=[ts]); row['hour_sin']=np.sin(2*np.pi*ts.hour/24); row['hour_cos']=np.cos(2*np.pi*ts.hour/24)
        row['weekday_sin']=np.sin(2*np.pi*ts.dayofweek/7); row['weekday_cos']=np.cos(2*np.pi*ts.dayofweek/7); row['weekend']=int(ts.dayofweek>=5)
        for lag in [1,2,3,24,48,168]: row[f'lag_{lag}']=history.iloc[-lag]
        row['rolling_mean_24']=history.iloc[-24:].mean(); row['rolling_std_24']=history.iloc[-24:].std(); row['rolling_mean_168']=history.iloc[-168:].mean()
        value=float(model.predict(row[X.columns])[0]); predictions.append(value); history.loc[ts]=value
    return np.array(predictions)

def forecasts(train, horizon=24):
    arima=ARIMA(train,order=(2,1,2)).fit().forecast(horizon).to_numpy()
    pdf=train.rename('y').reset_index(); pdf.columns=['ds','y']
    prophet=Prophet(daily_seasonality=True,weekly_seasonality=True,yearly_seasonality=False,uncertainty_samples=0).fit(pdf)
    future=pd.DataFrame({'ds':pd.date_range(train.index[-1]+pd.Timedelta(hours=1),periods=horizon,freq='h')})
    return {'ARIMA':arima,'Prophet':prophet.predict(future).yhat.to_numpy(),'XGBoost':xgb_recursive(train,horizon)}

def main():
    figures=ROOT/'outputs'/'figures'; metrics=ROOT/'outputs'/'metrics'; figures.mkdir(parents=True,exist_ok=True); metrics.mkdir(parents=True,exist_ok=True)
    series=load_hourly(DATA).dropna(); series=series.iloc[-24*180:]
    records=[]; final_plot=None
    for fold, offset in enumerate([72,48,24],1):
        train=series.iloc[:len(series)-offset]; actual=series.iloc[len(series)-offset:len(series)-offset+HORIZON]
        for name,pred in forecasts(train,HORIZON).items():
            records.append({'fold':fold,'model':name,'mae':mean_absolute_error(actual,pred),'rmse':mean_squared_error(actual,pred)**.5})
            if fold==3: final_plot=(actual, name, pred) if final_plot is None else final_plot
            if fold==3:
                pd.DataFrame({'actual':actual.to_numpy(),'forecast':pred},index=actual.index).to_csv(metrics/f'final_{name.lower()}_forecast.csv')
    scores=pd.DataFrame(records); scores.to_csv(metrics/'backtest_scores.csv',index=False); summary=scores.groupby('model')[['mae','rmse']].mean().sort_values('rmse'); summary.to_csv(metrics/'model_summary.csv')
    fig,ax=plt.subplots(figsize=(12,6)); actual=series.iloc[-24:]; ax.plot(actual.index,actual,label='Actual',color='black',linewidth=2)
    for name in summary.index:
        pred=pd.read_csv(metrics/f'final_{name.lower()}_forecast.csv')['forecast']; ax.plot(actual.index,pred,label=name)
    ax.set(title='Final 24-hour energy forecast',ylabel='Global active power (kW)'); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(figures/'actual_vs_forecast.png',dpi=160); plt.close(fig)
    payload={'hourly_rows':len(series),'folds':3,'horizon_hours':24,'best_model_by_rmse':summary.index[0],'scores':summary.to_dict('index')}; (metrics/'metrics.json').write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(summary.round(4)); return payload

if __name__=='__main__': main()
