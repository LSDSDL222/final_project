# Financial Data Analysis Webapp

This project is a comprehensive financial data analysis tool designed for stock return prediction and volatility modeling. It fulfills the requirements for the Financial Computing group project.

The current report/webapp uses:
- Main dataset: `AAPL`
- Robustness dataset: `MSFT`

## Features
- **Data Exploration**: Fetch historical stock data and check for stationarity (ADF + KPSS tests).
- **Time Series Modeling**: Implement ARIMA for returns and GARCH for volatility.
- **Machine Learning**: Random Forest Regressor for non-linear return prediction, plus simple ML benchmark (Linear Regression).
- **Empirical Comparison**: Out-of-sample metrics (MSE/MAE/RMSE, directional accuracy) computed on a common hold-out period.
- **Residual Diagnostics**: Ljung-Box, Jarque-Bera, and ARCH-LM checks for return models; standardized residual checks for GARCH.
- **Extra Work**: Volatility baselines (EWMA, rolling variance), risk metrics (VaR/CVaR), Kupiec VaR backtest, Diebold-Mariano test, and a toy directional trading backtest (Sharpe, max drawdown).
- **Interactive UI**: Adjust important parameters dynamically using Streamlit.
- **Static Report**: Includes a detailed report (`report.html`) with presented empirical results, residual diagnosis, and references.

## Reproducibility Note (Data Source Fallback)
- `fetch_data()` tries Yahoo Finance via `yfinance` first.
- If rate-limited or unavailable, it falls back to bundled local datasets in `data/AAPL.csv` and `data/MSFT.csv` for offline grading and reproducible demos.

## Regenerating Report Numbers
Run:
```bash
python3 generate_report_results.py > report_results.json
```
Then copy the results into `report.html` if you change the dataset/parameters.

For the extra-work sections (risk/backtest/DM/volatility baselines), run:
```bash
python3 generate_extended_results.py > extended_results.json
```

For the dual-dataset robustness comparison, run:
```bash
python3 generate_dual_dataset_results.py > dual_results.json
```

## How to Run Locally
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Deployment to Streamlit Cloud
1. Upload this folder to a public GitHub repository.
2. Sign in to [Streamlit Cloud](https://share.streamlit.io/).
3. Click "New app" and select your GitHub repository, branch, and `app.py` as the main file.
4. Click "Deploy!"
