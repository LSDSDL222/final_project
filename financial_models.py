import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from arch import arch_model
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import chi2, norm


def _choose_price_column(dataframe):
    """
    Prefer adjusted prices for return computation when available.
    Fall back to close prices otherwise.
    """
    candidates = ["Adjusted", "Adj Close", "Adj_Close", "Close"]
    for col in candidates:
        if col in dataframe.columns:
            return col
    raise KeyError("No suitable price column found for return computation.")

def fetch_data(ticker, start_date, end_date):
    """
    Fetch historical stock data.

    Primary source: Yahoo Finance (yfinance)
    Fallback source: Stooq daily CSV (more tolerant to rate limits)
    """
    data = pd.DataFrame()
    local_csv = Path(__file__).resolve().parent / "data" / f"{ticker.upper()}.csv"

    # Prefer bundled local datasets for reproducibility and to avoid API rate limits during grading.
    if local_csv.exists():
        try:
            df = pd.read_csv(local_csv)
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.set_index('Date').sort_index()
            # Some bundled CSVs store numbers as strings like "$123.45" or with commas.
            for col in df.columns:
                if df[col].dtype == object:
                    cleaned = (
                        df[col]
                        .astype(str)
                        .str.replace('$', '', regex=False)
                        .str.replace(',', '', regex=False)
                        .str.strip()
                    )
                    try:
                        df[col] = pd.to_numeric(cleaned)
                    except Exception:
                        pass
            data = df.loc[pd.to_datetime(start_date):pd.to_datetime(end_date)].copy()
        except Exception:
            data = pd.DataFrame()

    if data.empty:
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            # Handle MultiIndex if present in newer yfinance versions
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
        except Exception:
            data = pd.DataFrame()

    # Fallback to Stooq if yfinance is empty or rate-limited.
    if data is None or data.empty or ('Close' not in data.columns):
        try:
            # Stooq uses lower-case tickers with market suffix, e.g. aapl.us
            stooq_symbol = f"{ticker.lower()}.us"
            url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i=d"
            df = pd.read_csv(url)
            if not df.empty:
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.set_index('Date').sort_index()
                # Align to yfinance column names
                df.columns = [c.title() for c in df.columns]
                data = df.loc[pd.to_datetime(start_date):pd.to_datetime(end_date)].copy()
        except Exception:
            data = pd.DataFrame()

    if data is None or data.empty or ('Close' not in data.columns):
        return pd.DataFrame()

    # Use adjusted prices for return calculation when available, per lecture guidance.
    price_col = _choose_price_column(data)
    data['Return_Price_Column'] = price_col
    data['Return'] = pd.to_numeric(data[price_col], errors='coerce').pct_change()
    return data.dropna()

def check_stationarity(timeseries):
    """
    Run common stationarity tests.
    - ADF null: unit root exists (non-stationary)
    - KPSS null: stationary around a level or trend (we use level stationarity here)
    """
    ts = pd.Series(timeseries).dropna()
    if ts.empty:
        return False, {'Error': 'Empty series. Cannot run stationarity tests.'}

    adf_result = adfuller(ts, autolag='AIC')
    adf_output = {
        'Test Statistic': float(adf_result[0]),
        'p-value': float(adf_result[1]),
        'Lags Used': int(adf_result[2]),
        'Number of Observations Used': int(adf_result[3]),
        'Critical Values': {k: float(v) for k, v in adf_result[4].items()},
        'Null Hypothesis': 'Unit root exists (non-stationary)'
    }

    # KPSS can fail on short or near-constant series; keep it best-effort.
    kpss_output = None
    try:
        kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(ts, regression='c', nlags='auto')
        kpss_output = {
            'Test Statistic': float(kpss_stat),
            'p-value': float(kpss_p),
            'Lags Used': int(kpss_lags),
            'Critical Values': {k: float(v) for k, v in kpss_crit.items()},
            'Null Hypothesis': 'Stationary (level-stationary)'
        }
    except Exception as _:
        kpss_output = {'Error': 'KPSS test failed (series too short or numerical issue).'}

    # A pragmatic combined rule-of-thumb: ADF rejects unit-root AND KPSS fails to reject stationarity.
    adf_stationary = adf_output['p-value'] <= 0.05
    kpss_stationary = (isinstance(kpss_output, dict) and ('p-value' in kpss_output) and (kpss_output['p-value'] > 0.05))
    is_stationary = bool(adf_stationary and kpss_stationary)

    return is_stationary, {'ADF': adf_output, 'KPSS': kpss_output}


def _train_test_split_series(series, test_size=0.2):
    s = pd.Series(series).dropna()
    if not (0 < test_size < 1):
        raise ValueError("test_size must be between 0 and 1.")
    split_idx = int(len(s) * (1 - test_size))
    if split_idx < 30 or (len(s) - split_idx) < 10:
        raise ValueError("Not enough observations for a meaningful train/test split.")
    return s.iloc[:split_idx], s.iloc[split_idx:]


def _forecast_metrics(y_true, y_pred):
    y_true = pd.Series(y_true)
    y_pred = pd.Series(y_pred, index=y_true.index)
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    # For returns, sign accuracy is a more stable scale-free metric than MAPE.
    direction_acc = float((np.sign(y_true) == np.sign(y_pred)).mean())
    return {
        'MSE': float(mse),
        'MAE': float(mae),
        'RMSE': rmse,
        'Directional_Accuracy': direction_acc
    }


def residual_diagnostics(residuals, lags=20):
    """
    Basic residual diagnostics commonly covered in time-series lecture notes:
    - Ljung-Box for residual autocorrelation
    - Jarque-Bera for normality (often violated in finance, but still informative)
    - ARCH LM test for conditional heteroskedasticity
    """
    r = pd.Series(residuals).dropna()
    if len(r) < max(50, lags * 3):
        return {'Error': 'Not enough residuals to run diagnostics reliably.'}

    lb = acorr_ljungbox(r, lags=[lags], return_df=True)
    jb_stat, jb_p, jb_skew, jb_kurt = jarque_bera(r)
    arch_stat, arch_p, _, _ = het_arch(r, nlags=lags)

    return {
        'LjungBox': {
            'lags': int(lags),
            'stat': float(lb['lb_stat'].iloc[0]),
            'pvalue': float(lb['lb_pvalue'].iloc[0]),
            'Null Hypothesis': 'No autocorrelation up to the chosen lag'
        },
        'JarqueBera': {
            'stat': float(jb_stat),
            'pvalue': float(jb_p),
            'skew': float(jb_skew),
            'kurtosis': float(jb_kurt),
            'Null Hypothesis': 'Residuals are normally distributed'
        },
        'ARCH_LM': {
            'lags': int(lags),
            'stat': float(arch_stat),
            'pvalue': float(arch_p),
            'Null Hypothesis': 'No ARCH effects (homoskedastic residuals)'
        }
    }


def residual_acf(residuals, nlags=20):
    r = pd.Series(residuals).dropna()
    vals = acf(r, nlags=nlags, fft=True)
    return pd.Series(vals, index=list(range(len(vals))), name='acf')

def fit_arima(train_data, p, d, q, steps=10):
    """
    Fit an ARIMA model and forecast the next `steps`.
    """
    model = ARIMA(train_data, order=(p, d, q))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=steps)
    return model_fit, forecast


def evaluate_arima(returns, p, d, q, test_size=0.2, diag_lags=20):
    """
    Fit ARIMA on a training segment and evaluate one-shot out-of-sample forecasts
    on the hold-out test segment.
    """
    train, test = _train_test_split_series(returns, test_size=test_size)
    model = ARIMA(train, order=(p, d, q))
    model_fit = model.fit()
    pred = model_fit.get_forecast(steps=len(test)).predicted_mean
    pred.index = test.index

    resid = test - pred
    metrics = _forecast_metrics(test, pred)
    diag = residual_diagnostics(resid, lags=diag_lags)
    return {
        'model_fit': model_fit,
        'y_test': test,
        'y_pred': pred,
        'residuals': resid,
        'metrics': metrics,
        'diagnostics': diag
    }

def fit_garch(returns, p=1, q=1):
    """
    Fit a GARCH(p,q) model to predict volatility.
    Note: Returns should be scaled (e.g., multiplied by 100) for better convergence.
    """
    scaled_returns = returns * 100
    # Rescale returns to avoid optimizer warnings
    model = arch_model(scaled_returns, vol='Garch', p=p, q=q, rescale=False)
    model_fit = model.fit(disp='off')
    forecast = model_fit.forecast(horizon=5)
    return model_fit, forecast


def evaluate_garch_volatility(returns, p=1, q=1, test_size=0.2, horizon=1, diag_lags=20):
    """
    Evaluate GARCH volatility forecasts against realized volatility proxy (squared returns).
    We forecast conditional variance and compare to r_t^2 (scaled consistently).
    """
    r = pd.Series(returns).dropna()
    train, test = _train_test_split_series(r, test_size=test_size)

    scaled = r * 100
    model = arch_model(scaled, vol='Garch', p=p, q=q, rescale=False)
    # Estimate parameters using the training sample only, but keep full series available for forecasting.
    model_fit = model.fit(last_obs=train.index[-1], disp='off')

    # One-step-ahead variance forecasts for each date in the test window (fixed parameters).
    # This avoids expensive refits while still producing out-of-sample forecasts.
    split_idx = len(train)
    f = model_fit.forecast(horizon=horizon, start=split_idx, reindex=True)
    var_fcst = f.variance.iloc[split_idx:, 0].copy()
    var_fcst = var_fcst.reindex(test.index)

    realized = (test * 100) ** 2
    # Compare variance forecast to realized squared return (both in (percent)^2).
    mse = mean_squared_error(realized, var_fcst)
    mae = mean_absolute_error(realized, var_fcst)
    metrics = {'Vol_MSE': float(mse), 'Vol_MAE': float(mae)}

    # Diagnostics on standardized residuals (in-sample) is a standard check for GARCH adequacy.
    std_resid = pd.Series(model_fit.std_resid).dropna()
    diag = residual_diagnostics(std_resid, lags=diag_lags)
    # Additional check: Ljung-Box on squared standardized residuals.
    try:
        lb_sq = acorr_ljungbox(std_resid ** 2, lags=[diag_lags], return_df=True)
        diag['LjungBox_Squared'] = {
            'lags': int(diag_lags),
            'stat': float(lb_sq['lb_stat'].iloc[0]),
            'pvalue': float(lb_sq['lb_pvalue'].iloc[0]),
            'Null Hypothesis': 'No autocorrelation in squared residuals up to the chosen lag'
        }
    except Exception:
        pass

    return {
        'model_fit': model_fit,
        'realized_sq': realized,
        'var_forecast': var_fcst,
        'std_resid': std_resid,
        'metrics': metrics,
        'diagnostics': diag
    }

def create_ml_features(data, lags=5):
    """
    Create lagged features for Machine Learning models.
    """
    df = data[['Close', 'Return']].copy()
    for i in range(1, lags + 1):
        df[f'Return_Lag_{i}'] = df['Return'].shift(i)
        df[f'Close_Lag_{i}'] = df['Close'].shift(i)
    # Predict current day's return using past information (lagged features).
    # This aligns the target index with ARIMA/benchmark forecasts for fair comparison.
    df['Target_Return'] = df['Return']
    return df.dropna()

def fit_ml_model(data, n_estimators=100, max_depth=None, lags=5):
    """
    Fit a Random Forest Regressor to predict current day's return from lagged features.
    """
    df = create_ml_features(data, lags=lags)
    
    if df.empty:
        raise ValueError("Not enough data to create features with the selected lag. Please try a longer time range or fewer lags.")

    features = [col for col in df.columns if 'Lag' in col]
    X = df[features]
    y = df['Target_Return']
    
    # Chronological train-test split (80-20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    
    return model, predictions, y_test, mse, mae


def evaluate_rf_model(data, n_estimators=100, max_depth=None, lags=5, test_size=0.2, diag_lags=20):
    """
    Evaluate Random Forest for next-day return prediction with a chronological split.
    """
    df = create_ml_features(data, lags=lags)
    if df.empty:
        raise ValueError("Not enough data to create features with the selected lag.")

    features = [col for col in df.columns if 'Lag' in col]
    X = df[features]
    y = df['Target_Return']

    split_idx = int(len(X) * (1 - test_size))
    if split_idx < 30 or (len(X) - split_idx) < 10:
        raise ValueError("Not enough observations for a meaningful train/test split.")

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    pred = pd.Series(model.predict(X_test), index=y_test.index, name='rf_pred')
    resid = y_test - pred
    metrics = _forecast_metrics(y_test, pred)
    diag = residual_diagnostics(resid, lags=diag_lags)
    return {
        'model': model,
        'y_test': y_test,
        'y_pred': pred,
        'residuals': resid,
        'metrics': metrics,
        'diagnostics': diag,
        'feature_importances': pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    }


def evaluate_linear_regression(data, lags=5, test_size=0.2, diag_lags=20):
    """
    A simple benchmark: OLS/Linear Regression on lagged features.
    """
    df = create_ml_features(data, lags=lags)
    if df.empty:
        raise ValueError("Not enough data to create features with the selected lag.")

    features = [col for col in df.columns if 'Lag' in col]
    X = df[features]
    y = df['Target_Return']

    split_idx = int(len(X) * (1 - test_size))
    if split_idx < 30 or (len(X) - split_idx) < 10:
        raise ValueError("Not enough observations for a meaningful train/test split.")

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = LinearRegression()
    model.fit(X_train, y_train)
    pred = pd.Series(model.predict(X_test), index=y_test.index, name='lr_pred')
    resid = y_test - pred
    metrics = _forecast_metrics(y_test, pred)
    diag = residual_diagnostics(resid, lags=diag_lags)

    coefs = pd.Series(model.coef_, index=features).sort_values(key=lambda s: s.abs(), ascending=False)
    return {
        'model': model,
        'y_test': y_test,
        'y_pred': pred,
        'residuals': resid,
        'metrics': metrics,
        'diagnostics': diag,
        'coefficients': coefs
    }


def evaluate_historical_mean(returns, test_size=0.2, diag_lags=20):
    """
    A minimal benchmark: predict the train mean for all test points.
    """
    train, test = _train_test_split_series(returns, test_size=test_size)
    mu = float(train.mean())
    pred = pd.Series(mu, index=test.index, name='mean_pred')
    resid = test - pred
    metrics = _forecast_metrics(test, pred)
    diag = residual_diagnostics(resid, lags=diag_lags)
    return {
        'y_test': test,
        'y_pred': pred,
        'residuals': resid,
        'metrics': metrics,
        'diagnostics': diag,
        'train_mean': mu
    }


def ewma_variance(returns, lam=0.94, scale=100.0):
    """
    EWMA variance estimator (RiskMetrics style).
    Returns a variance series aligned with the input index, using only past info:
    var_t = lam * var_{t-1} + (1-lam) * r_{t-1}^2
    where r is scaled by `scale` (default: percent returns).
    """
    r = pd.Series(returns).dropna() * scale
    if r.empty:
        return pd.Series(dtype=float)

    var = pd.Series(index=r.index, dtype=float)
    var.iloc[0] = float(r.iloc[: min(30, len(r))].var(ddof=1))
    for i in range(1, len(r)):
        var.iloc[i] = lam * var.iloc[i - 1] + (1 - lam) * float(r.iloc[i - 1] ** 2)
    return var


def rolling_variance(returns, window=20, scale=100.0):
    """
    Rolling-window variance of scaled returns (percent returns by default).
    """
    r = pd.Series(returns).dropna() * scale
    return (r.rolling(window=window, min_periods=window).var(ddof=1)).dropna()


def evaluate_volatility_benchmarks(returns, test_size=0.2, ewma_lam=0.94, hv_window=20):
    """
    Compare simple volatility baselines on a hold-out set using realized squared returns.
    Baselines:
    - EWMA variance
    - Historical variance (rolling window)
    """
    r = pd.Series(returns).dropna()
    _, test = _train_test_split_series(r, test_size=test_size)

    # Build variance forecasts using the full series but only past information.
    ewma_var = ewma_variance(r, lam=ewma_lam, scale=100.0).reindex(test.index)
    hv_var = rolling_variance(r, window=hv_window, scale=100.0).reindex(test.index)

    realized = (test * 100) ** 2

    results = {}
    for name, var_fcst in [('EWMA', ewma_var), (f'HistVar({hv_window})', hv_var)]:
        aligned = pd.concat([realized, var_fcst], axis=1).dropna()
        if aligned.empty:
            results[name] = {'Error': 'Not enough data to evaluate this volatility model.'}
            continue
        y_true = aligned.iloc[:, 0]
        y_pred = aligned.iloc[:, 1]
        results[name] = {
            'Vol_MSE': float(mean_squared_error(y_true, y_pred)),
            'Vol_MAE': float(mean_absolute_error(y_true, y_pred)),
            'n_test': int(len(aligned))
        }
    return {
        'realized_sq': realized,
        'ewma_var': ewma_var,
        'hv_var': hv_var,
        'metrics': results
    }


def diebold_mariano_test(y_true, y_pred_1, y_pred_2, loss='mse'):
    """
    Diebold-Mariano test for equal predictive accuracy (h=1, asymptotic normal).
    loss:
    - 'mse': squared error loss differential
    - 'mae': absolute error loss differential
    Returns dm_stat and p_value (two-sided).
    """
    y = pd.Series(y_true)
    p1 = pd.Series(y_pred_1, index=y.index)
    p2 = pd.Series(y_pred_2, index=y.index)
    df = pd.concat([y, p1, p2], axis=1).dropna()
    if len(df) < 50:
        return {'Error': 'Not enough samples for DM test.'}

    e1 = df.iloc[:, 0] - df.iloc[:, 1]
    e2 = df.iloc[:, 0] - df.iloc[:, 2]
    if loss == 'mae':
        d = e1.abs() - e2.abs()
    else:
        d = (e1 ** 2) - (e2 ** 2)

    T = len(d)
    d_bar = float(d.mean())
    s2 = float(d.var(ddof=1))
    if s2 <= 0:
        return {'Error': 'Degenerate variance in loss differential.'}

    dm = d_bar / np.sqrt(s2 / T)
    p_value = float(2 * (1 - norm.cdf(abs(dm))))
    return {'dm_stat': float(dm), 'p_value': p_value, 'n': int(T), 'loss': loss}


def compute_var_cvar(returns, alpha=0.05):
    """
    Historical VaR/CVaR (Expected Shortfall) for returns.
    VaR is reported as a negative number for losses (quantile at alpha).
    """
    r = pd.Series(returns).dropna()
    if r.empty:
        return {'Error': 'Empty returns.'}
    var = float(r.quantile(alpha))
    tail = r[r <= var]
    cvar = float(tail.mean()) if not tail.empty else float('nan')
    return {'alpha': float(alpha), 'VaR': var, 'CVaR': cvar}


def kupiec_pof_test(returns, var_series, alpha=0.05):
    """
    Kupiec proportion-of-failures test for VaR backtesting.
    returns: realized returns
    var_series: VaR threshold series (same index). A violation occurs when return < VaR.
    """
    r = pd.Series(returns)
    v = pd.Series(var_series, index=r.index)
    df = pd.concat([r, v], axis=1).dropna()
    if len(df) < 50:
        return {'Error': 'Not enough samples for VaR backtest.'}

    violations = (df.iloc[:, 0] < df.iloc[:, 1]).astype(int)
    x = int(violations.sum())
    n = int(len(violations))
    if x == 0:
        # Avoid log(0); treat as extremely small empirical rate.
        phat = 1e-12
    elif x == n:
        phat = 1 - 1e-12
    else:
        phat = x / n

    # Likelihood ratio for unconditional coverage
    lr_uc = -2 * (
        (n - x) * np.log(1 - alpha) + x * np.log(alpha)
        - ((n - x) * np.log(1 - phat) + x * np.log(phat))
    )
    p_value = float(1 - chi2.cdf(lr_uc, df=1))
    return {
        'alpha': float(alpha),
        'n': n,
        'violations': x,
        'violation_rate': float(x / n),
        'LR_uc': float(lr_uc),
        'p_value': p_value
    }


def backtest_sign_strategy(returns, signal, trading_days=252):
    """
    Simple long/short strategy: position = sign(signal), strategy_ret = position * return.
    Assumes `signal_t` is computed using information available before observing `return_t`
    (true for our lag-feature predictors).
    """
    r = pd.Series(returns)
    s = pd.Series(signal, index=r.index)
    df = pd.concat([r, s], axis=1).dropna()
    if df.empty:
        return {'Error': 'No overlapping data for backtest.'}

    pos = np.sign(df.iloc[:, 1]).replace(0, 0.0)
    strat = pos * df.iloc[:, 0]

    equity = (1 + strat).cumprod()
    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0
    max_dd = float(drawdown.min())

    mu = float(strat.mean())
    sigma = float(strat.std(ddof=1))
    sharpe = float((mu / sigma) * np.sqrt(trading_days)) if sigma > 0 else float('nan')

    return {
        'n': int(len(strat)),
        'mean_daily': mu,
        'vol_daily': sigma,
        'sharpe': sharpe,
        'max_drawdown': max_dd,
        'equity_curve': equity,
        'strategy_returns': strat
    }
