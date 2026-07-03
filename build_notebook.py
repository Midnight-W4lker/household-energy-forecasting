from pathlib import Path
import nbformat as nbf
R=Path(__file__).resolve().parent; n=nbf.v4.new_notebook(); n.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}
n.cells=[
nbf.v4.new_markdown_cell("# Household Energy Forecasting\n\nForecast the next 24 hourly Global Active Power readings and compare ARIMA, Prophet, and recursive XGBoost."),
nbf.v4.new_markdown_cell("## Method\n\nMinute readings are parsed explicitly, hourly means require ≥45 valid minutes, and only short gaps are interpolated. Three expanding-window backtests use identical 24-hour horizons. Lag and rolling features are strictly past-looking; XGBoost feeds predictions back recursively."),
nbf.v4.new_code_cell("from pathlib import Path\nimport sys,pandas as pd\nfrom IPython.display import Image,display\nROOT=Path.cwd();sys.path.insert(0,str(ROOT))\nfrom src.features import load_hourly\nfrom run_analysis import main"),
nbf.v4.new_code_cell("hourly=load_hourly(ROOT/'data/household_power_consumption.txt'); display(hourly.describe().to_frame()); print(hourly.index.min(),hourly.index.max())"),
nbf.v4.new_markdown_cell("## Model comparison"),nbf.v4.new_code_cell("results=main(); display(pd.read_csv(ROOT/'outputs/metrics/model_summary.csv',index_col=0))"),
nbf.v4.new_code_cell("display(Image(filename=str(ROOT/'outputs/figures/actual_vs_forecast.png')))"),
nbf.v4.new_markdown_cell("## Conclusion\n\nRecursive XGBoost performs best (MAE ≈ 0.296, RMSE ≈ 0.377), followed by Prophet and ARIMA. ARIMA issued convergence warnings, so its result should be interpreted as a compact baseline rather than a fully tuned seasonal model. Results cover one household and a recent 180-day window; they do not establish general household demand behavior."),]
nbf.write(n,R/'03_energy_consumption_forecasting.ipynb')
