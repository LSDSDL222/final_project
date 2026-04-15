from datetime import date
import json
import pandas as pd
from scipy.stats import norm

from financial_models import (
    backtest_sign_strategy,
    compute_var_cvar,
    diebold_mariano_test,
    ewma_variance,
    evaluate_arima,
    evaluate_garch_volatility,
    evaluate_linear_regression,
    evaluate_rf_model,
    evaluate_volatility_benchmarks,
    fetch_data,
    kupiec_pof_test,
)


def main():
    ticker = "AAPL"
    start = "2018-01-01"
    end = str(date.today())

    test_size = 0.2
    arima_order = (1, 0, 1)
    lags = 5
    rf_n_estimators = 200
    rf_max_depth = 5

    ewma_lam = 0.94
    hv_window = 20
    var_alpha = 0.05

    data = fetch_data(ticker, start, end)
    returns = data["Return"].dropna()

    ar = evaluate_arima(returns, p=arima_order[0], d=arima_order[1], q=arima_order[2], test_size=test_size)
    rf = evaluate_rf_model(
        data,
        n_estimators=rf_n_estimators,
        max_depth=rf_max_depth,
        lags=lags,
        test_size=test_size,
    )
    lr = evaluate_linear_regression(data, lags=lags, test_size=test_size)

    common = ar["y_test"].index.intersection(rf["y_test"].index).intersection(lr["y_test"].index)
    y = ar["y_test"].reindex(common)
    ar_p = ar["y_pred"].reindex(common)
    rf_p = rf["y_pred"].reindex(common)
    lr_p = lr["y_pred"].reindex(common)

    dm_rf_vs_arima = diebold_mariano_test(y, rf_p, ar_p, loss="mse")
    dm_rf_vs_lr = diebold_mariano_test(y, rf_p, lr_p, loss="mse")

    bt_arima = backtest_sign_strategy(y, ar_p)
    bt_rf = backtest_sign_strategy(y, rf_p)
    bt_lr = backtest_sign_strategy(y, lr_p)

    vol_b = evaluate_volatility_benchmarks(returns, test_size=test_size, ewma_lam=ewma_lam, hv_window=hv_window)
    garch = evaluate_garch_volatility(returns, p=1, q=1, test_size=test_size)

    split_idx = int(len(returns) * (1 - test_size))
    r_train = returns.iloc[:split_idx]
    r_test = returns.iloc[split_idx:]

    hist_var = float(r_train.quantile(var_alpha))
    hist_var_s = pd.Series(hist_var, index=r_test.index)

    ewma_var = ewma_variance(returns, lam=ewma_lam, scale=1.0).reindex(r_test.index)
    ewma_var_s = -1.0 * (ewma_var ** 0.5) * norm.ppf(1 - var_alpha)

    payload = {
        "sample": {
            "ticker": ticker,
            "rows": int(len(returns)),
            "start": str(returns.index.min().date()),
            "end": str(returns.index.max().date()),
        },
        "params": {
            "test_size": test_size,
            "arima": arima_order,
            "lags": lags,
            "rf_n_estimators": rf_n_estimators,
            "rf_max_depth": rf_max_depth,
            "ewma_lam": ewma_lam,
            "hv_window": hv_window,
            "var_alpha": var_alpha,
        },
        "return_models": {
            "ARIMA(1,0,1)": ar["metrics"],
            "RandomForest": rf["metrics"],
            "LinearRegression": lr["metrics"],
        },
        "dm_tests": {
            "RF_vs_ARIMA_mse": dm_rf_vs_arima,
            "RF_vs_LR_mse": dm_rf_vs_lr,
        },
        "backtest": {
            "ARIMA": {k: v for k, v in bt_arima.items() if k not in ("equity_curve", "strategy_returns")},
            "RF": {k: v for k, v in bt_rf.items() if k not in ("equity_curve", "strategy_returns")},
            "LR": {k: v for k, v in bt_lr.items() if k not in ("equity_curve", "strategy_returns")},
        },
        "volatility": {
            "benchmarks": vol_b["metrics"],
            "garch": garch["metrics"],
        },
        "risk": {
            "train_hist_var_cvar": compute_var_cvar(r_train, alpha=var_alpha),
            "kupiec_hist_var": kupiec_pof_test(r_test, hist_var_s, alpha=var_alpha),
            "kupiec_ewma_var": kupiec_pof_test(r_test, ewma_var_s, alpha=var_alpha),
        },
    }

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
