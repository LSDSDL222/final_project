import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from scipy.stats import norm

from financial_models import (
    fetch_data,
    check_stationarity,
    fit_arima,
    fit_garch,
    fit_ml_model,
    evaluate_historical_mean,
    evaluate_arima,
    evaluate_linear_regression,
    evaluate_rf_model,
    evaluate_garch_volatility,
    evaluate_volatility_benchmarks,
    diebold_mariano_test,
    compute_var_cvar,
    kupiec_pof_test,
    backtest_sign_strategy,
    ewma_variance,
    residual_diagnostics,
    residual_acf
)

st.set_page_config(page_title="Financial Data Analysis Webapp", layout="wide")

st.title("Financial Data Analysis: Return and Volatility Prediction")
st.markdown("""
**Problem Statement:** The project aims to forecast stock returns and volatility using classical time series models (ARIMA, GARCH) and machine learning (Random Forest).
We evaluate the constraints, stationarity conditions, and differences among these models to guide algorithmic trading strategies.
""")

# Sidebar settings
st.sidebar.header("Data Parameters")
ticker = st.sidebar.selectbox("Dataset / Stock Ticker", ["AAPL", "MSFT"], index=0)
start_date = st.sidebar.date_input("Start Date", datetime(2020, 1, 1))
end_date = st.sidebar.date_input("End Date", datetime.today())

@st.cache_data
def load_data(ticker, start, end):
    return fetch_data(ticker, start, end)

data = load_data(ticker, start_date, end_date)

if data.empty:
    st.error("No data found for the selected ticker and dates.")
    st.stop()

# Basic Visualization
st.header("1. Data Exploration & Stationarity Check")
col1, col2 = st.columns(2)
with col1:
    st.subheader(f"{ticker} Closing Prices")
    fig = go.Figure(data=go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Close Price'))
    st.plotly_chart(fig, width='stretch')

with col2:
    st.subheader(f"{ticker} Daily Returns")
    fig2 = go.Figure(data=go.Scatter(x=data.index, y=data['Return'], mode='lines', name='Returns', line=dict(color='orange')))
    st.plotly_chart(fig2, width='stretch')

st.subheader("Stationarity Check (ADF & KPSS Tests)")
is_stationary, adf_output = check_stationarity(data['Return'].dropna())
if is_stationary:
    st.success("The return series looks stationary (ADF rejects unit root and KPSS does not reject stationarity).")
else:
    st.warning("The return series may be non-stationary. Consider differencing (d>0) and re-testing.")
st.json(adf_output)


st.header("2. Simple Models: ARIMA for Returns")
st.sidebar.header("ARIMA Parameters")
p = st.sidebar.slider("AR (p)", 0, 5, 1)
d = st.sidebar.slider("I (d)", 0, 2, 0)
q = st.sidebar.slider("MA (q)", 0, 5, 1)
forecast_steps = st.sidebar.slider("Forecast Steps", 1, 30, 10)

if st.button("Fit ARIMA Model"):
    with st.spinner("Fitting ARIMA..."):
        try:
            arima_fit, arima_forecast = fit_arima(data['Return'].dropna(), p, d, q, steps=forecast_steps)
            st.success("ARIMA model fitted successfully.")
            
            st.write(arima_fit.summary().tables[1])
            
            # Plot forecast
            forecast_index = pd.date_range(start=data.index[-1] + timedelta(days=1), periods=forecast_steps, freq='B')
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=data.index[-100:], y=data['Return'].iloc[-100:], mode='lines', name='Historical Returns'))
            fig3.add_trace(go.Scatter(x=forecast_index, y=arima_forecast, mode='lines', name='ARIMA Forecast', line=dict(color='red')))
            st.plotly_chart(fig3, width='stretch')
        except Exception as e:
            st.error(f"Error fitting ARIMA: {e}")

st.header("3. Volatility Model: GARCH")
st.sidebar.header("GARCH Parameters")
garch_p = st.sidebar.slider("GARCH p", 1, 3, 1)
garch_q = st.sidebar.slider("GARCH q", 1, 3, 1)

if st.button("Fit GARCH Model"):
    with st.spinner("Fitting GARCH..."):
        garch_fit, garch_forecast = fit_garch(data['Return'].dropna(), p=garch_p, q=garch_q)
        st.success("GARCH model fitted successfully.")
        st.write(garch_fit.summary())
        
        # Plot conditional volatility
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=data.index, y=garch_fit.conditional_volatility, mode='lines', name='Conditional Volatility', line=dict(color='purple')))
        st.plotly_chart(fig4, width='stretch')

st.header("4. Proposed Model: Machine Learning for Prediction")
st.sidebar.header("ML Hyperparameters")
n_estimators = st.sidebar.slider("Number of Trees", 10, 200, 100)
max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
lags = st.sidebar.slider("Feature Lags", 1, 10, 5)

if st.button("Fit Random Forest Model"):
    with st.spinner("Training Machine Learning Model..."):
        ml_model, predictions, y_test, mse, mae = fit_ml_model(data, n_estimators, max_depth, lags)
        
        st.success("Random Forest trained successfully.")
        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Mean Squared Error (MSE)", f"{mse:.6f}")
        col_m2.metric("Mean Absolute Error (MAE)", f"{mae:.6f}")
        
        # Plot Predictions vs Actual
        fig5 = go.Figure()
        fig5.add_trace(go.Scatter(x=y_test.index, y=y_test.values, mode='lines', name='Actual Returns', opacity=0.6))
        fig5.add_trace(go.Scatter(x=y_test.index, y=predictions, mode='lines', name='RF Predicted Returns', opacity=0.8, line=dict(color='green')))
        st.plotly_chart(fig5, width='stretch')

st.markdown("---")
st.header("5. Empirical Study: Out-of-sample Comparison")

st.sidebar.header("Evaluation Settings")
test_size = st.sidebar.slider("Test Set Proportion", 0.1, 0.4, 0.2, 0.05)
diag_lags = st.sidebar.slider("Diagnostics Lag (Ljung-Box/ARCH)", 5, 30, 20, 1)

st.markdown(
    "This section runs multiple models on the same hold-out test set and reports empirical results "
    "(MSE/MAE/RMSE and directional accuracy). It also provides residual diagnostics to check adequacy."
)

col_run1, col_run2 = st.columns(2)
with col_run1:
    run_return_cmp = st.button("Run Return Models Comparison")
with col_run2:
    run_vol_cmp = st.button("Run Volatility Comparison (GARCH)")

if run_return_cmp:
    with st.spinner("Running return-model comparison..."):
        def _metrics(y_true, y_pred):
            y_true = pd.Series(y_true)
            y_pred = pd.Series(y_pred, index=y_true.index)
            mse = float(((y_true - y_pred) ** 2).mean())
            mae = float((y_true - y_pred).abs().mean())
            rmse = float(np.sqrt(mse))
            direction_acc = float((np.sign(y_true) == np.sign(y_pred)).mean())
            return {
                'MSE': mse,
                'MAE': mae,
                'RMSE': rmse,
                'Directional_Accuracy': direction_acc
            }

        returns = data['Return'].dropna()

        mean_res = evaluate_historical_mean(returns, test_size=test_size, diag_lags=diag_lags)
        arima_res = evaluate_arima(returns, p=p, d=d, q=q, test_size=test_size, diag_lags=diag_lags)
        lr_res = evaluate_linear_regression(data, lags=lags, test_size=test_size, diag_lags=diag_lags)
        rf_res = evaluate_rf_model(
            data,
            n_estimators=n_estimators,
            max_depth=max_depth,
            lags=lags,
            test_size=test_size,
            diag_lags=diag_lags
        )

        # Real comparison: compute metrics on the common overlap of test dates across all models.
        common_idx = mean_res['y_test'].index
        common_idx = common_idx.intersection(arima_res['y_test'].index)
        common_idx = common_idx.intersection(lr_res['y_test'].index)
        common_idx = common_idx.intersection(rf_res['y_test'].index)

        mean_metrics = _metrics(mean_res['y_test'].reindex(common_idx), mean_res['y_pred'].reindex(common_idx))
        arima_metrics = _metrics(arima_res['y_test'].reindex(common_idx), arima_res['y_pred'].reindex(common_idx))
        lr_metrics = _metrics(lr_res['y_test'].reindex(common_idx), lr_res['y_pred'].reindex(common_idx))
        rf_metrics = _metrics(rf_res['y_test'].reindex(common_idx), rf_res['y_pred'].reindex(common_idx))

        metrics_df = pd.DataFrame(
            {
                'Historical Mean': mean_metrics,
                f'ARIMA({p},{d},{q})': arima_metrics,
                f'Linear Regression (lags={lags})': lr_metrics,
                f'Random Forest (lags={lags})': rf_metrics,
            }
        ).T
        st.subheader("Return Prediction: Metrics (Hold-out Test)")
        st.dataframe(metrics_df.style.format(precision=6), width='stretch')

        # Plot test predictions
        st.subheader("Return Prediction: Actual vs Predicted (Test Set)")
        if common_idx.empty:
            st.error("No overlapping test dates across models; please try a smaller lag or different date range.")
            st.stop()

        y_test = arima_res['y_test'].reindex(common_idx)
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Scatter(x=common_idx, y=y_test.values, mode='lines', name='Actual', opacity=0.6))
        fig_cmp.add_trace(go.Scatter(x=common_idx, y=mean_res['y_pred'].reindex(common_idx).values, mode='lines', name='Mean', opacity=0.7))
        fig_cmp.add_trace(go.Scatter(x=common_idx, y=arima_res['y_pred'].reindex(common_idx).values, mode='lines', name=f'ARIMA({p},{d},{q})', opacity=0.8))
        fig_cmp.add_trace(go.Scatter(x=common_idx, y=lr_res['y_pred'].reindex(common_idx).values, mode='lines', name='LinearReg', opacity=0.8))
        fig_cmp.add_trace(go.Scatter(x=common_idx, y=rf_res['y_pred'].reindex(common_idx).values, mode='lines', name='RandomForest', opacity=0.8))
        st.plotly_chart(fig_cmp, width='stretch')

        st.subheader("Residual Diagnostics (Test Residuals)")
        diag_cols = st.columns(2)

        with diag_cols[0]:
            st.markdown("**ARIMA Residual Diagnostics**")
            arima_resid = (arima_res['y_test'] - arima_res['y_pred']).reindex(common_idx)
            st.json(residual_diagnostics(arima_resid, lags=diag_lags))
            acf_vals = residual_acf(arima_resid, nlags=diag_lags)
            fig_acf = go.Figure(go.Bar(x=acf_vals.index, y=acf_vals.values, name='ACF'))
            fig_acf.update_layout(title="ARIMA Residual ACF", xaxis_title="Lag", yaxis_title="ACF")
            st.plotly_chart(fig_acf, width='stretch')

        with diag_cols[1]:
            st.markdown("**Random Forest Residual Diagnostics**")
            rf_resid = (rf_res['y_test'] - rf_res['y_pred']).reindex(common_idx)
            st.json(residual_diagnostics(rf_resid, lags=diag_lags))
            acf_vals = residual_acf(rf_resid, nlags=diag_lags)
            fig_acf = go.Figure(go.Bar(x=acf_vals.index, y=acf_vals.values, name='ACF'))
            fig_acf.update_layout(title="RF Residual ACF", xaxis_title="Lag", yaxis_title="ACF")
            st.plotly_chart(fig_acf, width='stretch')


        st.subheader("Benchmark Interpretations")
        st.markdown(
            "- If Ljung-Box p-value is small, residuals remain autocorrelated: the model misses structure.\n"
            "- If ARCH-LM p-value is small, residual variance is time-varying: consider volatility models.\n"
            "- Finance returns are often non-normal, so JB rejection is common; interpret accordingly."
        )

if run_vol_cmp:
    with st.spinner("Running GARCH volatility evaluation..."):
        returns = data['Return'].dropna()
        garch_eval = evaluate_garch_volatility(
            returns,
            p=garch_p,
            q=garch_q,
            test_size=test_size,
            horizon=1,
            diag_lags=diag_lags
        )
        st.subheader("Volatility Forecast: Metrics (Compare to Squared Returns)")
        st.json(garch_eval['metrics'])

        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(x=garch_eval['realized_sq'].index, y=garch_eval['realized_sq'].values, mode='lines', name='Realized (r^2)', opacity=0.5))
        fig_vol.add_trace(go.Scatter(x=garch_eval['var_forecast'].index, y=garch_eval['var_forecast'].values, mode='lines', name='GARCH Forecast Var', opacity=0.9))
        st.plotly_chart(fig_vol, width='stretch')

        st.subheader("GARCH Residual Diagnostics (Standardized Residuals)")
        st.json(garch_eval['diagnostics'])

st.markdown("---")
st.header("6. Advanced Analysis: Risk, Backtest, and Statistical Tests")

st.sidebar.header("Advanced Settings")
ewma_lambda = st.sidebar.slider("EWMA Lambda", 0.80, 0.99, 0.94, 0.01)
hv_window = st.sidebar.slider("Historical Volatility Window", 10, 60, 20, 1)
var_alpha = st.sidebar.slider("VaR Alpha", 0.01, 0.10, 0.05, 0.01)

col_adv1, col_adv2 = st.columns(2)
with col_adv1:
    run_risk = st.button("Run Risk & Volatility Benchmarks")
with col_adv2:
    run_backtest = st.button("Run Backtest & DM Test")

if run_risk:
    with st.spinner("Running advanced risk analysis..."):
        returns = data['Return'].dropna()
        vol_bench = evaluate_volatility_benchmarks(
            returns,
            test_size=test_size,
            ewma_lam=ewma_lambda,
            hv_window=hv_window
        )
        garch_eval = evaluate_garch_volatility(
            returns,
            p=garch_p,
            q=garch_q,
            test_size=test_size,
            horizon=1,
            diag_lags=diag_lags
        )

        vol_metrics = pd.DataFrame(vol_bench['metrics']).T
        vol_metrics.loc[f'GARCH({garch_p},{garch_q})'] = garch_eval['metrics']
        st.subheader("Volatility Benchmarks")
        st.dataframe(vol_metrics.style.format(precision=6), width='stretch')

        fig_vcmp = go.Figure()
        realized = vol_bench['realized_sq']
        fig_vcmp.add_trace(go.Scatter(x=realized.index, y=realized.values, mode='lines', name='Realized (r^2)', opacity=0.45))
        fig_vcmp.add_trace(go.Scatter(x=vol_bench['ewma_var'].index, y=vol_bench['ewma_var'].values, mode='lines', name=f'EWMA ({ewma_lambda:.2f})', opacity=0.8))
        fig_vcmp.add_trace(go.Scatter(x=vol_bench['hv_var'].index, y=vol_bench['hv_var'].values, mode='lines', name=f'HistVar({hv_window})', opacity=0.8))
        fig_vcmp.add_trace(go.Scatter(x=garch_eval['var_forecast'].index, y=garch_eval['var_forecast'].values, mode='lines', name=f'GARCH({garch_p},{garch_q})', opacity=0.8))
        st.plotly_chart(fig_vcmp, width='stretch')

        # Historical and EWMA VaR
        split_idx = int(len(returns) * (1 - test_size))
        test_returns = returns.iloc[split_idx:]
        hist_var = float(returns.iloc[:split_idx].quantile(var_alpha))
        hist_var_series = pd.Series(hist_var, index=test_returns.index)
        ewma_var_series = -1.0 * np.sqrt(ewma_variance(returns, lam=ewma_lambda, scale=1.0).reindex(test_returns.index)) * norm.ppf(1 - var_alpha)

        hist_bt = kupiec_pof_test(test_returns, hist_var_series, alpha=var_alpha)
        ewma_bt = kupiec_pof_test(test_returns, ewma_var_series, alpha=var_alpha)
        tail_metrics = pd.DataFrame(
            {
                'Historical_VaR_CVaR': compute_var_cvar(returns.iloc[:split_idx], alpha=var_alpha),
                'Kupiec_Historical_VaR': hist_bt,
                'Kupiec_EWMA_VaR': ewma_bt,
            }
        )
        st.subheader("Risk Metrics and VaR Backtest")
        st.dataframe(tail_metrics, width='stretch')

if run_backtest:
    with st.spinner("Running backtest and predictive-accuracy tests..."):
        returns = data['Return'].dropna()
        arima_res = evaluate_arima(returns, p=p, d=d, q=q, test_size=test_size, diag_lags=diag_lags)
        rf_res = evaluate_rf_model(
            data,
            n_estimators=n_estimators,
            max_depth=max_depth,
            lags=lags,
            test_size=test_size,
            diag_lags=diag_lags
        )
        lr_res = evaluate_linear_regression(data, lags=lags, test_size=test_size, diag_lags=diag_lags)

        common_idx = arima_res['y_test'].index
        common_idx = common_idx.intersection(rf_res['y_test'].index)
        common_idx = common_idx.intersection(lr_res['y_test'].index)

        y_common = arima_res['y_test'].reindex(common_idx)
        arima_pred = arima_res['y_pred'].reindex(common_idx)
        rf_pred = rf_res['y_pred'].reindex(common_idx)
        lr_pred = lr_res['y_pred'].reindex(common_idx)

        dm_rf_vs_arima = diebold_mariano_test(y_common, rf_pred, arima_pred, loss='mse')
        dm_rf_vs_lr = diebold_mariano_test(y_common, rf_pred, lr_pred, loss='mse')

        st.subheader("Diebold-Mariano Predictive Accuracy Tests")
        st.dataframe(pd.DataFrame({
            'RF vs ARIMA': dm_rf_vs_arima,
            'RF vs LinearReg': dm_rf_vs_lr,
        }), width='stretch')

        bt_arima = backtest_sign_strategy(y_common, arima_pred)
        bt_rf = backtest_sign_strategy(y_common, rf_pred)
        bt_lr = backtest_sign_strategy(y_common, lr_pred)

        backtest_df = pd.DataFrame({
            'ARIMA Strategy': {k: v for k, v in bt_arima.items() if k not in ('equity_curve', 'strategy_returns')},
            'RF Strategy': {k: v for k, v in bt_rf.items() if k not in ('equity_curve', 'strategy_returns')},
            'LinearReg Strategy': {k: v for k, v in bt_lr.items() if k not in ('equity_curve', 'strategy_returns')},
        })
        st.subheader("Directional Trading Backtest")
        st.dataframe(backtest_df.style.format(precision=6), width='stretch')

        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=bt_arima['equity_curve'].index, y=bt_arima['equity_curve'].values, mode='lines', name='ARIMA'))
        fig_eq.add_trace(go.Scatter(x=bt_rf['equity_curve'].index, y=bt_rf['equity_curve'].values, mode='lines', name='RF'))
        fig_eq.add_trace(go.Scatter(x=bt_lr['equity_curve'].index, y=bt_lr['equity_curve'].values, mode='lines', name='LinearReg'))
        fig_eq.update_layout(title="Strategy Equity Curves", xaxis_title="Date", yaxis_title="Equity")
        st.plotly_chart(fig_eq, width='stretch')

st.markdown("---")
st.header("7. Robustness Check: AAPL vs MSFT")
st.markdown(
    "This section compares the same modeling pipeline across two datasets "
    "(Apple and Microsoft) to check whether the conclusion is dataset-specific."
)

run_robustness = st.button("Run AAPL vs MSFT Robustness Comparison")

if run_robustness:
    with st.spinner("Running robustness comparison on AAPL and MSFT..."):
        robust_rows = []
        for ticker_name in ["AAPL", "MSFT"]:
            robust_data = fetch_data(ticker_name, "2020-01-01", end_date)
            robust_returns = robust_data["Return"].dropna()

            robust_mean = evaluate_historical_mean(robust_returns, test_size=test_size, diag_lags=diag_lags)
            robust_arima = evaluate_arima(robust_returns, p=p, d=d, q=q, test_size=test_size, diag_lags=diag_lags)
            robust_lr = evaluate_linear_regression(robust_data, lags=lags, test_size=test_size, diag_lags=diag_lags)
            robust_rf = evaluate_rf_model(
                robust_data,
                n_estimators=n_estimators,
                max_depth=max_depth,
                lags=lags,
                test_size=test_size,
                diag_lags=diag_lags
            )

            common_idx = robust_mean['y_test'].index
            common_idx = common_idx.intersection(robust_arima['y_test'].index)
            common_idx = common_idx.intersection(robust_lr['y_test'].index)
            common_idx = common_idx.intersection(robust_rf['y_test'].index)

            if common_idx.empty:
                continue

            def _m(y_true, y_pred):
                y_true = pd.Series(y_true).reindex(common_idx)
                y_pred = pd.Series(y_pred).reindex(common_idx)
                mse = float(((y_true - y_pred) ** 2).mean())
                mae = float((y_true - y_pred).abs().mean())
                rmse = float(np.sqrt(mse))
                direction = float((np.sign(y_true) == np.sign(y_pred)).mean())
                return mse, mae, rmse, direction

            for model_name, res in [
                ("Historical Mean", robust_mean),
                (f"ARIMA({p},{d},{q})", robust_arima),
                ("Linear Regression", robust_lr),
                ("Random Forest", robust_rf),
            ]:
                mse, mae, rmse, direction = _m(res['y_test'], res['y_pred'])
                robust_rows.append(
                    {
                        "Ticker": ticker_name,
                        "Model": model_name,
                        "MSE": mse,
                        "MAE": mae,
                        "RMSE": rmse,
                        "Directional_Accuracy": direction,
                        "Common_Test_Size": int(len(common_idx))
                    }
                )

        robust_df = pd.DataFrame(robust_rows)
        st.dataframe(robust_df.style.format(precision=6), width='stretch')

        if not robust_df.empty:
            fig_rb = go.Figure()
            for model_name in robust_df["Model"].unique():
                subset = robust_df[robust_df["Model"] == model_name]
                fig_rb.add_trace(
                    go.Bar(
                        x=[f"{row.Ticker} - {row.Model}" for row in subset.itertuples()],
                        y=subset["Directional_Accuracy"],
                        name=model_name
                    )
                )
            fig_rb.update_layout(
                title="Directional Accuracy Across AAPL and MSFT",
                xaxis_title="Ticker - Model",
                yaxis_title="Directional Accuracy",
                barmode="group"
            )
            st.plotly_chart(fig_rb, width='stretch')

st.markdown("### References")
st.markdown("""
1. Tsay, R. S. (2010). *Analysis of Financial Time Series*. John Wiley & Sons.
2. Box, G. E. P., et al. (2015). *Time Series Analysis: Forecasting and Control*.
3. Scikit-learn documentation: Random Forest Regression.
4. RiskMetrics technical document for EWMA-style volatility modeling.
""")
