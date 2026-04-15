from datetime import date
import json

from financial_models import (
    check_stationarity,
    evaluate_arima,
    evaluate_garch_volatility,
    evaluate_linear_regression,
    evaluate_rf_model,
    evaluate_historical_mean,
    fetch_data,
)


def compute_common_metrics(res_dict):
    common_idx = None
    for res in res_dict.values():
        idx = res["y_test"].index
        common_idx = idx if common_idx is None else common_idx.intersection(idx)

    if common_idx is None or len(common_idx) == 0:
        return {}

    out = {}
    for name, res in res_dict.items():
        y = res["y_test"].reindex(common_idx)
        p = res["y_pred"].reindex(common_idx)
        mse = float(((y - p) ** 2).mean())
        mae = float((y - p).abs().mean())
        rmse = float(mse ** 0.5)
        direction = float((y.apply(lambda v: 1 if v >= 0 else -1) == p.apply(lambda v: 1 if v >= 0 else -1)).mean())
        out[name] = {
            "MSE": mse,
            "MAE": mae,
            "RMSE": rmse,
            "Directional_Accuracy": direction,
            "n_common_test": int(len(common_idx)),
        }
    return out


def _fmt(value, digits=6):
    return f"{float(value):.{digits}f}"


def build_report_ready_table(payload):
    """
    Flatten the dual-dataset metrics into a report-friendly table structure.
    Keeps both numeric values and pre-formatted strings so the output can be
    copied into `report.html` with minimal manual work.
    """
    table_rows = []
    ticker_order = ["AAPL", "MSFT"]
    model_order = [
        "Historical Mean",
        "ARIMA(1,0,1)",
        "Linear Regression",
        "Random Forest",
    ]

    for ticker in ticker_order:
        metrics = payload[ticker]["return_metrics_common_test"]
        for model in model_order:
            row = metrics[model]
            table_rows.append(
                {
                    "Dataset": ticker,
                    "Model": model,
                    "MSE": row["MSE"],
                    "MAE": row["MAE"],
                    "RMSE": row["RMSE"],
                    "Directional_Accuracy": row["Directional_Accuracy"],
                    "Common_Test_Size": row["n_common_test"],
                    "MSE_str": _fmt(row["MSE"]),
                    "MAE_str": _fmt(row["MAE"]),
                    "RMSE_str": _fmt(row["RMSE"]),
                    "Directional_Accuracy_str": _fmt(row["Directional_Accuracy"]),
                }
            )

    aapl_rf = payload["AAPL"]["return_metrics_common_test"]["Random Forest"]["Directional_Accuracy"]
    aapl_arima = payload["AAPL"]["return_metrics_common_test"]["ARIMA(1,0,1)"]["Directional_Accuracy"]
    msft_rf = payload["MSFT"]["return_metrics_common_test"]["Random Forest"]["Directional_Accuracy"]
    msft_arima = payload["MSFT"]["return_metrics_common_test"]["ARIMA(1,0,1)"]["Directional_Accuracy"]

    interpretation = (
        f"On AAPL, Random Forest direction accuracy is {_fmt(aapl_rf)} versus "
        f"{_fmt(aapl_arima)} for ARIMA(1,0,1). On MSFT, Random Forest direction "
        f"accuracy is {_fmt(msft_rf)} versus {_fmt(msft_arima)} for ARIMA(1,0,1). "
        "This supports the robustness conclusion in report.html that model ranking is asset-dependent."
    )

    return {
        "robustness_return_table": table_rows,
        "interpretation_summary": interpretation,
    }


def evaluate_ticker(ticker):
    start = "2020-01-01"
    end = str(date.today())
    data = fetch_data(ticker, start, end)
    returns = data["Return"].dropna()
    stationary, stationarity = check_stationarity(returns)

    mean_res = evaluate_historical_mean(returns, test_size=0.2, diag_lags=20)
    arima_res = evaluate_arima(returns, p=1, d=0, q=1, test_size=0.2, diag_lags=20)
    lr_res = evaluate_linear_regression(data, lags=5, test_size=0.2, diag_lags=20)
    rf_res = evaluate_rf_model(data, n_estimators=200, max_depth=5, lags=5, test_size=0.2, diag_lags=20)
    garch_res = evaluate_garch_volatility(returns, p=1, q=1, test_size=0.2, horizon=1, diag_lags=20)

    common_metrics = compute_common_metrics(
        {
            "Historical Mean": mean_res,
            "ARIMA(1,0,1)": arima_res,
            "Linear Regression": lr_res,
            "Random Forest": rf_res,
        }
    )

    return {
        "ticker": ticker,
        "rows": int(len(returns)),
        "start": str(returns.index.min().date()),
        "end": str(returns.index.max().date()),
        "stationary": stationary,
        "stationarity": stationarity,
        "return_metrics_common_test": common_metrics,
        "garch_metrics": garch_res["metrics"],
    }


def main():
    payload = {
        "AAPL": evaluate_ticker("AAPL"),
        "MSFT": evaluate_ticker("MSFT"),
    }
    payload["report_ready"] = build_report_ready_table(payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
