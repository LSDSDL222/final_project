{
  "sample": {
    "ticker": "AAPL",
    "rows": 1314,
    "start": "2020-01-03",
    "end": "2025-03-26"
  },
  "params": {
    "test_size": 0.2,
    "arima": [
      1,
      0,
      1
    ],
    "lags": 5,
    "rf_n_estimators": 200,
    "rf_max_depth": 5,
    "ewma_lam": 0.94,
    "hv_window": 20,
    "var_alpha": 0.05
  },
  "return_models": {
    "ARIMA(1,0,1)": {
      "MSE": 0.00023745101762405091,
      "MAE": 0.011175510351649057,
      "RMSE": 0.015409445727346942,
      "Directional_Accuracy": 0.5817490494296578
    },
    "RandomForest": {
      "MSE": 0.00023859948981950997,
      "MAE": 0.011201200152993451,
      "RMSE": 0.015446665977469376,
      "Directional_Accuracy": 0.5954198473282443
    },
    "LinearRegression": {
      "MSE": 0.0002645934195699135,
      "MAE": 0.012060099113477354,
      "RMSE": 0.016266327783796608,
      "Directional_Accuracy": 0.46564885496183206
    }
  },
  "dm_tests": {
    "RF_vs_ARIMA_mse": {
      "dm_stat": 0.3732843015601081,
      "p_value": 0.7089368590003238,
      "n": 262,
      "loss": "mse"
    },
    "RF_vs_LR_mse": {
      "dm_stat": -2.365060955763764,
      "p_value": 0.018027103571502723,
      "n": 262,
      "loss": "mse"
    }
  },
  "backtest": {
    "ARIMA": {
      "n": 262,
      "mean_daily": 0.0011314950724522887,
      "vol_daily": 0.015457680855121204,
      "sharpe": 1.162006616437014,
      "max_drawdown": -0.18959713950233947
    },
    "RF": {
      "n": 262,
      "mean_daily": 0.001384216281831904,
      "vol_daily": 0.015437023284579144,
      "sharpe": 1.4234449122502144,
      "max_drawdown": -0.15330936321183342
    },
    "LR": {
      "n": 262,
      "mean_daily": -0.0004479606303924257,
      "vol_daily": 0.015492696545058091,
      "sharpe": -0.45900044129276024,
      "max_drawdown": -0.20286022763047906
    }
  },
  "volatility": {
    "benchmarks": {
      "EWMA": {
        "Vol_MSE": 27.00221727480214,
        "Vol_MAE": 2.602262103905742,
        "n_test": 263
      },
      "HistVar(20)": {
        "Vol_MSE": 24.9303819867808,
        "Vol_MAE": 2.4945435422507636,
        "n_test": 263
      }
    },
    "garch": {
      "Vol_MSE": 22.15926895984592,
      "Vol_MAE": 2.549941972811244
    }
  },
  "risk": {
    "train_hist_var_cvar": {
      "alpha": 0.05,
      "VaR": -0.032260077397840814,
      "CVaR": -0.04637098002752088
    },
    "kupiec_hist_var": {
      "alpha": 0.05,
      "n": 263,
      "violations": 6,
      "violation_rate": 0.022813688212927757,
      "LR_uc": 5.086740939224384,
      "p_value": 0.024109459280575618
    },
    "kupiec_ewma_var": {
      "alpha": 0.05,
      "n": 263,
      "violations": 16,
      "violation_rate": 0.060836501901140684,
      "LR_uc": 0.6099766615673019,
      "p_value": 0.4347965976092123
    }
  }
}
