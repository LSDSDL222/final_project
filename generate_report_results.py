from datetime import date
import json

from financial_models import (
    check_stationarity,
    evaluate_arima,
    evaluate_garch_volatility,
    evaluate_historical_mean,
    evaluate_linear_regression,
    evaluate_rf_model,
    fetch_data,
)


def main():
    ticker = "AAPL"
    start = "2018-01-01"
    end = str(date.today())
    test_size = 0.2
    diag_lags = 20
    arima_order = (1, 0, 1)
    rf_n_estimators = 200
    rf_max_depth = 5
    lags = 5
    garch_order = (1, 1)

    data = fetch_data(ticker, start, end)
    returns = data["Return"].dropna()
    stationary, stationarity_output = check_stationarity(returns)

    mean_res = evaluate_historical_mean(returns, test_size=test_size, diag_lags=diag_lags)
    arima_res = evaluate_arima(
        returns,
        p=arima_order[0],
        d=arima_order[1],
        q=arima_order[2],
        test_size=test_size,
        diag_lags=diag_lags,
    )
    lr_res = evaluate_linear_regression(data, lags=lags, test_size=test_size, diag_lags=diag_lags)
    rf_res = evaluate_rf_model(
        data,
        n_estimators=rf_n_estimators,
        max_depth=rf_max_depth,
        lags=lags,
        test_size=test_size,
        diag_lags=diag_lags,
    )
    garch_res = evaluate_garch_volatility(
        returns,
        p=garch_order[0],
        q=garch_order[1],
        test_size=test_size,
        horizon=1,
        diag_lags=diag_lags,
    )

    common = mean_res["y_test"].index
    common = common.intersection(arima_res["y_test"].index)
    common = common.intersection(lr_res["y_test"].index)
    common = common.intersection(rf_res["y_test"].index)

    def common_metrics(res):
        y = res["y_test"].reindex(common)
        p = res["y_pred"].reindex(common)
        mse = float(((y - p) ** 2).mean())
        mae = float((y - p).abs().mean())
        rmse = float(mse ** 0.5)
        direction = float((y.apply(lambda v: 1 if v >= 0 else -1) == p.apply(lambda v: 1 if v >= 0 else -1)).mean())
        return {
            "MSE": mse,
            "MAE": mae,
            "RMSE": rmse,
            "Directional_Accuracy": direction,
            "n_common_test": int(len(common)),
        }

    payload = {
        "sample": {
            "ticker": ticker,
            "rows": len(data),
            "return_rows": len(returns),
            "start": str(data.index.min().date()),
            "end": str(data.index.max().date()),
            "stationary": stationary,
            "stationarity": stationarity_output,
        },
        "params": {
            "test_size": test_size,
            "diag_lags": diag_lags,
            "arima": arima_order,
            "rf_n_estimators": rf_n_estimators,
            "rf_max_depth": rf_max_depth,
            "lags": lags,
            "garch": garch_order,
        },
        "metrics": {
            "Historical Mean": common_metrics(mean_res),
            "ARIMA(1,0,1)": common_metrics(arima_res),
            "Linear Regression": common_metrics(lr_res),
            "Random Forest": common_metrics(rf_res),
            "GARCH volatility": garch_res["metrics"],
        },
        "diagnostics": {
            "Historical Mean": mean_res["diagnostics"],
            "ARIMA(1,0,1)": arima_res["diagnostics"],
            "Linear Regression": lr_res["diagnostics"],
            "Random Forest": rf_res["diagnostics"],
            "GARCH volatility": garch_res["diagnostics"],
        },
        "rf_features": rf_res["feature_importances"].head(5).round(6).to_dict(),
        "lr_coeffs": lr_res["coefficients"].head(5).round(6).to_dict(),
    }

    print(json.dumps(payload, indent=2, default=float))


if __name__ == "__main__":
    main()
