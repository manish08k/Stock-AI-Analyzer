"""
Stock Market Analysis & Prediction Platform
============================================
Models: LSTM (NumPy), Regression, Monte Carlo, Black-Scholes,
        ARIMA, Exponential Smoothing, Random Forest / GBM
No TensorFlow / Keras dependency.
"""

import streamlit as st
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Stock AI Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem; font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #888; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460; border-radius: 12px;
        padding: 1rem; text-align: center;
    }
    .metric-card h4 { color: #e94560; font-size: 0.78rem; margin: 0; text-transform: uppercase; }
    .metric-card p  { color: #eee; font-size: 1.45rem; font-weight: 700; margin: 0.25rem 0 0; }
    .welcome-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #0f3460 100%);
        border: 1px solid #533483; border-radius: 16px; padding: 2rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300)
def load_stock_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    import yfinance as yf
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check the symbol and try again.")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.dropna(inplace=True)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]

    for w in [10, 20, 50, 200]:
        df[f"MA{w}"] = c.rolling(w).mean()

    df["EMA20"] = c.ewm(span=20, adjust=False).mean()

    std20 = c.rolling(20).std()
    df["BB_upper"] = df["MA20"] + 2 * std20
    df["BB_lower"] = df["MA20"] - 2 * std20
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / (df["MA20"] + 1e-9)

    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - 100 / (1 + gain / (loss + 1e-9))

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["Vol_MA20"]  = df["Volume"].rolling(20).mean()
    df["Vol_ratio"] = df["Volume"] / (df["Vol_MA20"] + 1e-9)
    df["Daily_Ret"] = c.pct_change()
    df["Log_Ret"]   = np.log(c / c.shift(1))
    df["Volatility"]= df["Log_Ret"].rolling(20).std() * np.sqrt(252)

    hl  = df["High"] - df["Low"]
    hpc = (df["High"] - c.shift()).abs()
    lpc = (df["Low"]  - c.shift()).abs()
    df["ATR"] = pd.concat([hl, hpc, lpc], axis=1).max(axis=1).rolling(14).mean()

    df["Momentum"] = c / c.shift(10) - 1
    low14  = df["Low"].rolling(14).min()
    high14 = df["High"].rolling(14).max()
    df["Stoch_K"] = 100 * (c - low14) / (high14 - low14 + 1e-9)
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    return df


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 – LSTM  (pure NumPy — no TensorFlow)
# ══════════════════════════════════════════════════════════════════════════════

class _NumpyLSTM:
    """Minimal single-layer LSTM in pure NumPy."""

    def __init__(self, hidden: int = 32):
        rng = np.random.default_rng(42)
        s   = 1 + hidden  # input_size=1 + hidden_size

        def W(r, c): return rng.uniform(-0.1, 0.1, (r, c))

        self.hs = hidden
        self.Wi = W(hidden, s); self.bi = np.zeros(hidden)
        self.Wf = W(hidden, s); self.bf = np.ones(hidden)
        self.Wc = W(hidden, s); self.bc = np.zeros(hidden)
        self.Wo = W(hidden, s); self.bo = np.zeros(hidden)
        self.Wy = W(1, hidden); self.by = np.zeros(1)

    @staticmethod
    def _sig(x):  return 1 / (1 + np.exp(-np.clip(x, -15, 15)))
    @staticmethod
    def _tanh(x): return np.tanh(np.clip(x, -15, 15))

    def _forward(self, seq):
        h = np.zeros(self.hs)
        cell = np.zeros(self.hs)
        for x in seq:
            xh = np.concatenate([[x], h])
            i  = self._sig (self.Wi @ xh + self.bi)
            f  = self._sig (self.Wf @ xh + self.bf)
            g  = self._tanh(self.Wc @ xh + self.bc)
            o  = self._sig (self.Wo @ xh + self.bo)
            cell = f * cell + i * g
            h    = o * self._tanh(cell)
        return float((self.Wy @ h + self.by)[0])

    def train(self, X, y, epochs: int, lr: float = 0.002):
        n   = len(X)
        losses = []
        eps = 1e-4
        rng = np.random.default_rng(0)
        for ep in range(epochs):
            idx    = rng.permutation(n)[:min(150, n)]
            ep_mse = 0.0
            for i in idx:
                pred = self._forward(X[i])
                err  = pred - float(y[i])
                ep_mse += err ** 2
                # Update only output layer via exact gradient (fast path)
                h_out = np.zeros(self.hs)
                cell  = np.zeros(self.hs)
                for x in X[i]:
                    xh   = np.concatenate([[x], h_out])
                    i_g  = self._sig (self.Wi @ xh + self.bi)
                    f_g  = self._sig (self.Wf @ xh + self.bf)
                    g_g  = self._tanh(self.Wc @ xh + self.bc)
                    o_g  = self._sig (self.Wo @ xh + self.bo)
                    cell = f_g * cell + i_g * g_g
                    h_out = o_g * self._tanh(cell)
                grad_Wy = np.outer(np.array([err]), h_out)
                grad_by = np.array([err])
                self.Wy -= lr * np.clip(grad_Wy, -1, 1)
                self.by -= lr * np.clip(grad_by, -1, 1)
            losses.append(ep_mse / len(idx))
        return losses

    def predict(self, X):
        return np.array([self._forward(seq) for seq in X])

    def forecast(self, last_seq, steps: int):
        seq = list(last_seq)
        out = []
        for _ in range(steps):
            p = self._forward(seq)
            out.append(p)
            seq = seq[1:] + [p]
        return np.array(out)


def run_lstm(df: pd.DataFrame, seq_len: int = 30,
             epochs: int = 25, forecast_days: int = 30) -> dict:
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    prices = df["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(prices).flatten()

    X_all, y_all = [], []
    for i in range(seq_len, len(scaled)):
        X_all.append(scaled[i - seq_len:i])
        y_all.append(scaled[i])
    X_all = np.array(X_all)
    y_all = np.array(y_all)

    split   = int(len(X_all) * 0.85)
    X_tr, X_te = X_all[:split], X_all[split:]
    y_tr, y_te = y_all[:split], y_all[split:]

    model  = _NumpyLSTM(hidden=32)
    losses = model.train(X_tr, y_tr, epochs=epochs, lr=0.002)

    pred_sc   = model.predict(X_te)
    pred_sc   = np.clip(pred_sc, 0, 1)
    pred_pr   = scaler.inverse_transform(pred_sc.reshape(-1, 1)).flatten()
    actual_pr = scaler.inverse_transform(y_te.reshape(-1, 1)).flatten()

    fut_sc = model.forecast(list(scaled[-seq_len:]), forecast_days)
    fut_sc = np.clip(fut_sc, 0, 1)
    future_pr = scaler.inverse_transform(fut_sc.reshape(-1, 1)).flatten()

    mae  = mean_absolute_error(actual_pr, pred_pr)
    rmse = np.sqrt(mean_squared_error(actual_pr, pred_pr))
    mape = np.mean(np.abs((pred_pr - actual_pr) / (actual_pr + 1e-9))) * 100

    return {
        "model": "LSTM (NumPy)",
        "actual": actual_pr, "predicted": pred_pr, "future": future_pr,
        "losses": losses, "mae": mae, "rmse": rmse, "mape": mape,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 – REGRESSION SUITE
# ══════════════════════════════════════════════════════════════════════════════

def run_regression(df: pd.DataFrame, forecast_days: int = 30) -> dict:
    from sklearn.linear_model  import LinearRegression, Ridge
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.pipeline      import Pipeline
    from sklearn.metrics       import mean_absolute_error, mean_squared_error

    df_c = df.dropna().copy()
    feat_cols = [c for c in
                 ["MA10","MA20","MA50","EMA20","RSI","MACD","BB_width",
                  "Vol_ratio","Volatility","ATR","Momentum"]
                 if c in df_c.columns]

    X = df_c[feat_cols].values
    y = df_c["Close"].values

    split = int(len(X) * 0.85)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    models = {
        "Linear":     Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())]),
        "Polynomial": Pipeline([("sc", StandardScaler()),
                                ("pf", PolynomialFeatures(degree=2, include_bias=False)),
                                ("lr", LinearRegression())]),
        "Ridge":      Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1.0))]),
    }

    results  = {}
    best_key = None
    best_rmse = np.inf

    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        mae  = mean_absolute_error(y_te, pred)
        mape = np.mean(np.abs((pred - y_te) / (y_te + 1e-9))) * 100
        results[name] = {"pred": pred, "rmse": rmse, "mae": mae, "mape": mape, "pipe": pipe}
        if rmse < best_rmse:
            best_rmse = rmse
            best_key  = name

    rng = np.random.default_rng(0)
    cur = X[-1:].copy()
    future = []
    for _ in range(forecast_days):
        p = results[best_key]["pipe"].predict(cur)[0]
        future.append(p)
        cur = cur * (1 + rng.normal(0, 0.001, cur.shape))

    return {
        "model": "Regression",
        "best_variant": best_key,
        "actual": y_te, "results": results,
        "future": np.array(future),
        "dates_test": df_c.index[split:],
    }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 – MONTE CARLO (GBM)
# ══════════════════════════════════════════════════════════════════════════════

def run_monte_carlo(df: pd.DataFrame, simulations: int = 1000,
                    forecast_days: int = 252) -> dict:
    log_ret = np.log(df["Close"] / df["Close"].shift(1)).dropna()
    mu      = float(log_ret.mean())
    sigma   = float(log_ret.std())
    S0      = float(df["Close"].iloc[-1])
    dt      = 1 / 252

    rng   = np.random.default_rng(42)
    paths = np.zeros((forecast_days, simulations))
    paths[0] = S0
    for t in range(1, forecast_days):
        Z = rng.standard_normal(simulations)
        paths[t] = paths[t - 1] * np.exp(
            (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
        )

    pct = lambda p: np.percentile(paths, p, axis=1)
    final = paths[-1]

    return {
        "model": "Monte Carlo",
        "paths": paths,
        "pct5":  pct(5),  "pct25": pct(25), "pct50": pct(50),
        "pct75": pct(75), "pct95": pct(95),
        "S0": S0, "mu": mu, "sigma": sigma,
        "VaR_95": float(np.percentile(final, 5)),
        "expected_return": float((np.percentile(final, 50) - S0) / S0 * 100),
        "final_distribution": final,
        "simulations": simulations,
        "forecast_days": forecast_days,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 4 – BLACK-SCHOLES
# ══════════════════════════════════════════════════════════════════════════════

def run_black_scholes(df: pd.DataFrame, risk_free_rate: float = 0.05,
                      T: float = 1.0) -> dict:
    from scipy.stats import norm

    S     = float(df["Close"].iloc[-1])
    sigma = float(np.log(df["Close"] / df["Close"].shift(1)).dropna().std() * np.sqrt(252))
    r     = risk_free_rate

    strikes = {"ITM (90%)": S * 0.90, "ATM (100%)": S, "OTM (110%)": S * 1.10}

    def price_and_greeks(K, option="call"):
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        pdf1 = float(norm.pdf(d1))
        if option == "call":
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            delta = float(norm.cdf(d1))
            rho   = K * T * np.exp(-r * T) * float(norm.cdf(d2)) / 100
            theta = (-(S * pdf1 * sigma) / (2 * np.sqrt(T))
                     - r * K * np.exp(-r * T) * float(norm.cdf(d2))) / 365
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            delta = float(norm.cdf(d1)) - 1
            rho   = -K * T * np.exp(-r * T) * float(norm.cdf(-d2)) / 100
            theta = (-(S * pdf1 * sigma) / (2 * np.sqrt(T))
                     + r * K * np.exp(-r * T) * float(norm.cdf(-d2))) / 365
        gamma = pdf1 / (S * sigma * np.sqrt(T))
        vega  = S * pdf1 * np.sqrt(T) / 100
        return float(price), {"delta": delta, "gamma": gamma,
                               "theta": theta, "vega": vega, "rho": rho}

    options = {}
    for label, K in strikes.items():
        cp, cg = price_and_greeks(K, "call")
        pp, pg = price_and_greeks(K, "put")
        options[label] = {"K": K, "call": cp, "put": pp,
                          "call_greeks": cg, "put_greeks": pg}

    tenors    = [0.083, 0.25, 0.5, 1.0, 2.0]
    moneyness = np.linspace(0.80, 1.20, 9)
    iv_surface = np.array([
        [sigma * (1 + 0.04 * abs(1 - m) + 0.02 / t) for m in moneyness]
        for t in tenors
    ])

    return {
        "model": "Black-Scholes",
        "S": S, "sigma": sigma, "r": r, "T": T,
        "options": options,
        "iv_surface": iv_surface,
        "tenors": tenors,
        "moneyness": moneyness,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 5 – ARIMA
# ══════════════════════════════════════════════════════════════════════════════

def run_arima(df: pd.DataFrame, forecast_days: int = 30) -> dict:
    from statsmodels.tsa.arima.model import ARIMA
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    prices = df["Close"].values
    split  = int(len(prices) * 0.85)
    train, test = prices[:split], prices[split:]

    history = list(train)
    preds   = []
    for obs in test:
        fit  = ARIMA(history, order=(2, 1, 2)).fit()
        yhat = float(fit.forecast(steps=1).iloc[0])
        preds.append(yhat)
        history.append(float(obs))

    preds = np.array(preds)
    mae   = mean_absolute_error(test, preds)
    rmse  = np.sqrt(mean_squared_error(test, preds))
    mape  = np.mean(np.abs((preds - test) / (test + 1e-9))) * 100

    final_fit = ARIMA(prices, order=(2, 1, 2)).fit()
    future    = final_fit.forecast(steps=forecast_days).values

    return {
        "model": "ARIMA(2,1,2)",
        "actual": test, "predicted": preds, "future": future,
        "mae": mae, "rmse": rmse, "mape": mape,
        "aic": final_fit.aic, "bic": final_fit.bic,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 6 – RANDOM FOREST + GRADIENT BOOSTING
# ══════════════════════════════════════════════════════════════════════════════

def run_random_forest(df: pd.DataFrame, forecast_days: int = 30) -> dict:
    from sklearn.ensemble  import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics   import mean_absolute_error, mean_squared_error
    from sklearn.preprocessing import StandardScaler

    df_c = df.dropna().copy()
    feat_cols = [c for c in
                 ["MA10","MA20","MA50","EMA20","RSI","MACD","MACD_signal",
                  "BB_width","Vol_ratio","Volatility","ATR","Momentum","Stoch_K","Stoch_D"]
                 if c in df_c.columns]

    X = df_c[feat_cols].values
    y = df_c["Close"].values

    split = int(len(X) * 0.85)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s  = sc.transform(X_te)

    rf = RandomForestRegressor(n_estimators=200, max_depth=10,
                                random_state=42, n_jobs=-1)
    rf.fit(X_tr_s, y_tr)
    pred_rf = rf.predict(X_te_s)

    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                    max_depth=4, random_state=42)
    gb.fit(X_tr_s, y_tr)
    pred_gb = gb.predict(X_te_s)

    importance = pd.Series(rf.feature_importances_,
                            index=feat_cols).sort_values(ascending=False)

    rng = np.random.default_rng(0)
    cur = sc.transform(X[-1:].copy())
    future_rf, future_gb = [], []
    for _ in range(forecast_days):
        future_rf.append(float(rf.predict(cur)[0]))
        future_gb.append(float(gb.predict(cur)[0]))
        cur = cur * (1 + rng.normal(0, 0.001, cur.shape))

    def m(pred, actual):
        return {
            "mae":  mean_absolute_error(actual, pred),
            "rmse": np.sqrt(mean_squared_error(actual, pred)),
            "mape": np.mean(np.abs((pred - actual) / (actual + 1e-9))) * 100,
        }

    return {
        "model": "RF / GBM",
        "actual": y_te,
        "pred_rf": pred_rf, "pred_gb": pred_gb,
        "future_rf": np.array(future_rf), "future_gb": np.array(future_gb),
        "metrics_rf": m(pred_rf, y_te), "metrics_gb": m(pred_gb, y_te),
        "feature_importance": importance,
        "dates_test": df_c.index[split:],
    }


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 7 – HOLT-WINTERS
# ══════════════════════════════════════════════════════════════════════════════

def run_holt_winters(df: pd.DataFrame, forecast_days: int = 30) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    prices = df["Close"].values
    split  = int(len(prices) * 0.85)
    train, test = prices[:split], prices[split:]

    fit    = ExponentialSmoothing(train, trend="add", seasonal=None,
                                   damped_trend=True).fit(optimized=True)
    pred   = fit.forecast(len(test))
    future = fit.forecast(len(test) + forecast_days)[len(test):]

    mae  = mean_absolute_error(test, pred)
    rmse = np.sqrt(mean_squared_error(test, pred))
    mape = np.mean(np.abs((pred - test) / (test + 1e-9))) * 100

    return {
        "model": "Holt-Winters",
        "actual": test, "predicted": pred, "future": future,
        "mae": mae, "rmse": rmse, "mape": mape,
        "alpha": fit.params["smoothing_level"],
        "beta":  fit.params.get("smoothing_trend"),
    }


# ══════════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def chart_candlestick(df: pd.DataFrame, title: str = ""):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
        increasing_line_color="#00d4aa", decreasing_line_color="#ff4d6d",
    ), row=1, col=1)

    for ma, col in [("MA20","#f4c542"), ("MA50","#42b4f4"), ("MA200","#f442d9")]:
        if ma in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[ma], name=ma,
                                     line=dict(color=col, width=1.2)), row=1, col=1)

    if "BB_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"],
                                 line=dict(color="rgba(255,255,255,0.15)", dash="dot"),
                                 showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"],
                                 line=dict(color="rgba(255,255,255,0.15)", dash="dot"),
                                 fill="tonexty", fillcolor="rgba(255,255,255,0.03)",
                                 showlegend=False), row=1, col=1)

    vol_chg = df["Volume"].pct_change().fillna(0)
    colors  = ["#00d4aa" if v >= 0 else "#ff4d6d" for v in vol_chg]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colors,
                          name="Volume", opacity=0.7), row=2, col=1)

    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                                  line=dict(color="#a78bfa", width=1.5)), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red",   row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

    fig.update_layout(
        title=title, template="plotly_dark", height=660,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02),
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
    )
    return fig


def chart_forecast(df: pd.DataFrame, actual, predicted, future, model_name: str):
    import plotly.graph_objects as go

    n_test    = len(actual)
    test_idx  = df.index[-n_test:]
    last_date = df.index[-1]
    fut_dates = pd.date_range(last_date + pd.Timedelta(days=1),
                               periods=len(future), freq="B")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index[-200:], y=df["Close"].iloc[-200:].values,
                              name="Historical", line=dict(color="#555", width=1.5)))
    fig.add_trace(go.Scatter(x=test_idx, y=actual,
                              name="Actual", line=dict(color="#00d4aa", width=2)))
    fig.add_trace(go.Scatter(x=test_idx, y=predicted,
                              name="Predicted",
                              line=dict(color="#f4c542", width=2, dash="dot")))
    if len(future) > 0:
        fig.add_trace(go.Scatter(x=fut_dates, y=future,
                                  name="Forecast",
                                  line=dict(color="#ff4d6d", width=2.5),
                                  mode="lines+markers", marker_size=4))
    fig.update_layout(template="plotly_dark", height=440,
                      title=f"{model_name} – Predicted vs Actual + Forecast",
                      paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
    return fig


def chart_monte_carlo(mc: dict):
    import plotly.graph_objects as go
    fd = mc["forecast_days"]
    x  = list(range(fd))

    fig = go.Figure()
    sample = mc["paths"][:, :min(60, mc["simulations"])]
    for i in range(sample.shape[1]):
        fig.add_trace(go.Scatter(x=x, y=sample[:, i], mode="lines",
                                  opacity=0.07,
                                  line=dict(color="#667eea", width=0.8),
                                  showlegend=False))

    fig.add_trace(go.Scatter(x=x, y=mc["pct95"], name="95th",
                              line=dict(color="rgba(255,77,109,0.6)", dash="dash")))
    fig.add_trace(go.Scatter(x=x, y=mc["pct75"], name="75th",
                              fill="tonexty", fillcolor="rgba(255,77,109,0.05)",
                              line=dict(color="rgba(255,77,109,0.3)")))
    fig.add_trace(go.Scatter(x=x, y=mc["pct50"], name="Median",
                              fill="tonexty", fillcolor="rgba(0,212,170,0.05)",
                              line=dict(color="#00d4aa", width=2.5)))
    fig.add_trace(go.Scatter(x=x, y=mc["pct25"], name="25th",
                              fill="tonexty", fillcolor="rgba(0,212,170,0.05)",
                              line=dict(color="rgba(0,212,170,0.3)")))
    fig.add_trace(go.Scatter(x=x, y=mc["pct5"], name="5th",
                              line=dict(color="rgba(0,212,170,0.6)", dash="dash")))

    fig.update_layout(template="plotly_dark", height=480,
                      title=f"Monte Carlo GBM – {mc['simulations']:,} Simulations",
                      xaxis_title="Trading Days Ahead", yaxis_title="Price ($)",
                      paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="main-header">📈 Stock AI Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">LSTM · Regression · Monte Carlo · Black-Scholes · '
    'ARIMA · Random Forest · Holt-Winters</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("⚙️ Settings")

    ticker = st.text_input(
        "Stock Ticker", value="AAPL",
        help="e.g. AAPL, TSLA, GOOGL, MSFT, RELIANCE.NS"
    ).upper().strip()

    period = st.selectbox("Historical Period",
                           ["6mo", "1y", "2y", "3y", "5y"], index=2)

    forecast_days = st.slider("Forecast Days", 10, 90, 30)

    st.markdown("---")
    st.subheader("🧠 Models to Run")
    do_lstm  = st.checkbox("LSTM (NumPy, no TF)",          value=True)
    do_reg   = st.checkbox("Regression Suite",             value=True)
    do_mc    = st.checkbox("Monte Carlo",                  value=True)
    do_bs    = st.checkbox("Black-Scholes Options",        value=True)
    do_arima = st.checkbox("ARIMA",                        value=False,
                            help="Rolling validation — slow on large datasets")
    do_rf    = st.checkbox("Random Forest / GBM",          value=True)
    do_hw    = st.checkbox("Holt-Winters",                 value=True)

    st.markdown("---")
    st.subheader("📐 Parameters")
    mc_sims     = st.slider("MC Simulations",      200, 2000, 1000, 200)
    lstm_epochs = st.slider("LSTM Epochs",          10,   60,   25,   5)
    risk_free   = st.slider("Risk-Free Rate (%)",  0.0,  10.0,  5.0, 0.5) / 100
    bs_maturity = st.slider("Option Maturity (yr)", 0.1,   3.0,  1.0, 0.1)

    st.markdown("---")
    analyze_btn = st.button("🚀 Analyze", use_container_width=True, type="primary")


# ══════════════════════════════════════════════════════════════════════════════
# LANDING PAGE  — shown when Analyze has NOT been clicked
# ══════════════════════════════════════════════════════════════════════════════

if not analyze_btn:
    st.markdown("""
    <div class="welcome-box">
        <h2 style="color:#a78bfa;margin-top:0">Welcome 👋</h2>
        <p style="color:#ccc;font-size:1.05rem">
            Enter any stock ticker in the sidebar, choose your models,
            then click <strong style="color:#667eea">🚀 Analyze</strong> to run all predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎯 What this app does")
    st.markdown("""
    | Model | Type | Purpose |
    |---|---|---|
    | **LSTM** | Deep Learning (NumPy) | Sequential price pattern recognition |
    | **Regression** | Statistical / ML | Linear, Polynomial & Ridge on 11 indicators |
    | **Monte Carlo** | Stochastic | GBM price distribution & VaR simulation |
    | **Black-Scholes** | Mathematical | Option pricing, Greeks & IV surface |
    | **ARIMA** | Time Series | Auto-regressive integrated moving average |
    | **Random Forest** | Ensemble ML | Tree-based forecasting + feature importance |
    | **Gradient Boosting** | Ensemble ML | Sequential boosted regression |
    | **Holt-Winters** | Smoothing | Damped additive trend extrapolation |
    """)

    col1, col2, col3 = st.columns(3)
    col1.info("📊 Interactive candlestick with Bollinger Bands, MA, RSI, Volume")
    col2.info("🎲 Monte Carlo with percentile bands, VaR & final price distribution")
    col3.info("⚖️ Black-Scholes option table + 3-D implied volatility surface")

    st.warning("👈 Configure settings in the sidebar and click **🚀 Analyze** to begin.")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# LOAD & ENRICH DATA
# ══════════════════════════════════════════════════════════════════════════════

with st.spinner(f"📡 Fetching {ticker} data…"):
    try:
        df_raw = load_stock_data(ticker, period)
        df_ind = add_indicators(df_raw)
        df     = df_ind.dropna().copy()
    except Exception as e:
        st.error(f"❌ {e}")
        st.stop()

if len(df) < 120:
    st.error("Not enough rows (need ≥ 120). Try a longer period or a different ticker.")
    st.stop()


# ── KPI strip ─────────────────────────────────────────────────────────────────
S        = float(df["Close"].iloc[-1])
prev     = float(df["Close"].iloc[-2])
chg      = (S - prev) / prev * 100
h52      = float(df["High"].rolling(min(252, len(df))).max().iloc[-1])
l52      = float(df["Low"].rolling(min(252, len(df))).min().iloc[-1])
vol_pct  = float(df["Volatility"].iloc[-1]) * 100
rsi_val  = float(df["RSI"].iloc[-1])

kpis = [
    ("Current Price",   f"${S:,.2f}"),
    ("Day Change",      f"{'▲' if chg >= 0 else '▼'} {abs(chg):.2f}%"),
    ("52-Week High",    f"${h52:,.2f}"),
    ("52-Week Low",     f"${l52:,.2f}"),
    ("Ann. Volatility", f"{vol_pct:.1f}%"),
    ("RSI (14)",        f"{rsi_val:.1f}"),
]
cols = st.columns(6)
for col, (label, val) in zip(cols, kpis):
    col.markdown(
        f'<div class="metric-card"><h4>{label}</h4><p>{val}</p></div>',
        unsafe_allow_html=True,
    )
st.markdown("<br>", unsafe_allow_html=True)


# ── Tabs ──────────────────────────────────────────────────────────────────────
(tab_chart, tab_lstm, tab_reg, tab_mc,
 tab_bs, tab_arima, tab_rf, tab_hw, tab_summary) = st.tabs([
    "📊 Chart", "🤖 LSTM", "📉 Regression",
    "🎲 Monte Carlo", "⚖️ Black-Scholes",
    "📐 ARIMA", "🌲 Random Forest",
    "〰️ Holt-Winters", "🏆 Summary",
])


# ── CHART ─────────────────────────────────────────────────────────────────────
with tab_chart:
    st.subheader(f"{ticker} — Interactive Price Chart")
    st.plotly_chart(chart_candlestick(df, f"{ticker} | {period}"),
                    use_container_width=True)

    import plotly.graph_objects as go
    import plotly.express as px

    ca, cb = st.columns(2)
    with ca:
        st.subheader("Return Distribution")
        rets = df["Daily_Ret"].dropna()
        fig_r = go.Figure()
        fig_r.add_trace(go.Histogram(x=rets, nbinsx=80, marker_color="#667eea",
                                      opacity=0.85, name="Returns"))
        fig_r.add_vline(x=float(rets.mean()), line_color="yellow", line_dash="dash",
                         annotation_text=f"μ={rets.mean():.4f}")
        fig_r.update_layout(template="plotly_dark", height=300,
                             paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
        st.plotly_chart(fig_r, use_container_width=True)

    with cb:
        st.subheader("Indicator Correlation")
        cc = [c for c in ["Close","RSI","MACD","Volatility","BB_width","Momentum","ATR"]
              if c in df.columns]
        corr = df[cc].corr()
        fig_c = px.imshow(corr, color_continuous_scale="RdBu_r",
                           zmin=-1, zmax=1, height=300, aspect="auto")
        fig_c.update_layout(template="plotly_dark",
                             paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
        st.plotly_chart(fig_c, use_container_width=True)


# ── LSTM ──────────────────────────────────────────────────────────────────────
with tab_lstm:
    if do_lstm:
        with st.spinner("🤖 Training LSTM (pure NumPy — no TensorFlow)…"):
            try:
                res = run_lstm(df, epochs=lstm_epochs, forecast_days=forecast_days)
                st.plotly_chart(
                    chart_forecast(df, res["actual"], res["predicted"],
                                   res["future"], res["model"]),
                    use_container_width=True,
                )
                c1, c2, c3 = st.columns(3)
                c1.metric("MAE",  f"${res['mae']:.2f}")
                c2.metric("RMSE", f"${res['rmse']:.2f}")
                c3.metric("MAPE", f"{res['mape']:.2f}%")

                fig_l = go.Figure()
                fig_l.add_trace(go.Scatter(y=res["losses"], name="Training Loss",
                                            line=dict(color="#667eea", width=2)))
                fig_l.update_layout(template="plotly_dark", height=280,
                                     title="LSTM Training Loss",
                                     xaxis_title="Epoch", yaxis_title="MSE",
                                     paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
                st.plotly_chart(fig_l, use_container_width=True)

                delta_pct = (res["future"][-1] - S) / S * 100
                arrow = "▲" if delta_pct >= 0 else "▼"
                st.info(
                    f"**{forecast_days}-day target:** ${res['future'][-1]:,.2f}  "
                    f"({arrow} {abs(delta_pct):.2f}% vs current ${S:,.2f})"
                )
            except Exception as e:
                st.error(f"LSTM error: {e}")
    else:
        st.info("Enable **LSTM** in the sidebar.")


# ── REGRESSION ────────────────────────────────────────────────────────────────
with tab_reg:
    if do_reg:
        with st.spinner("📉 Running regression models…"):
            try:
                res = run_regression(df, forecast_days)
                rows = [
                    {"Variant": k, "RMSE": f"${v['rmse']:.2f}",
                     "MAE": f"${v['mae']:.2f}", "MAPE": f"{v['mape']:.2f}%"}
                    for k, v in res["results"].items()
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                bv   = res["best_variant"]
                pred = res["results"][bv]["pred"]
                st.plotly_chart(
                    chart_forecast(df, res["actual"], pred,
                                   res["future"], f"Regression – {bv}"),
                    use_container_width=True,
                )
                st.success(
                    f"Best variant: **{bv}** | RMSE ${res['results'][bv]['rmse']:.2f}"
                )
            except Exception as e:
                st.error(f"Regression error: {e}")
    else:
        st.info("Enable **Regression Suite** in the sidebar.")


# ── MONTE CARLO ───────────────────────────────────────────────────────────────
with tab_mc:
    if do_mc:
        with st.spinner("🎲 Running Monte Carlo simulations…"):
            try:
                res = run_monte_carlo(df, mc_sims, forecast_days)
                st.plotly_chart(chart_monte_carlo(res), use_container_width=True)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Current Price",   f"${res['S']:,.2f}")
                c2.metric("Median Forecast", f"${res['pct50'][-1]:,.2f}")
                c3.metric("VaR 95%",         f"${res['VaR_95']:,.2f}")
                c4.metric("Expected Return", f"{res['expected_return']:.2f}%")

                fig_fd = go.Figure()
                fig_fd.add_trace(go.Histogram(
                    x=res["final_distribution"], nbinsx=80,
                    marker_color="#667eea", opacity=0.85, name="Final Price",
                ))
                fig_fd.add_vline(x=res["VaR_95"],    line_color="red",   line_dash="dash",
                                  annotation_text="VaR 95%")
                fig_fd.add_vline(x=res["pct50"][-1], line_color="green", line_dash="dash",
                                  annotation_text="Median")
                fig_fd.add_vline(x=res["S"],          line_color="white", line_dash="dot",
                                  annotation_text="Current")
                fig_fd.update_layout(template="plotly_dark", height=300,
                                      title="Final Price Distribution",
                                      paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
                st.plotly_chart(fig_fd, use_container_width=True)

                st.markdown(
                    f"**μ (annual drift):** `{res['mu']*252:.4f}` &nbsp;|&nbsp; "
                    f"**σ (annual vol):** `{res['sigma']*np.sqrt(252):.4f}` &nbsp;|&nbsp; "
                    f"**Simulations:** `{res['simulations']:,}`"
                )
            except Exception as e:
                st.error(f"Monte Carlo error: {e}")
    else:
        st.info("Enable **Monte Carlo** in the sidebar.")


# ── BLACK-SCHOLES ─────────────────────────────────────────────────────────────
with tab_bs:
    if do_bs:
        with st.spinner("⚖️ Computing Black-Scholes options…"):
            try:
                res = run_black_scholes(df, risk_free, bs_maturity)
                st.markdown(
                    f"**Spot:** `${res['S']:,.2f}` | "
                    f"**Hist. Vol:** `{res['sigma']*100:.2f}%` | "
                    f"**Risk-Free:** `{res['r']*100:.2f}%` | "
                    f"**Maturity:** `{res['T']} yr`"
                )

                rows = []
                for label, d in res["options"].items():
                    rows.append({
                        "Strike": label, "K": f"${d['K']:,.2f}",
                        "Call ($)": f"${d['call']:.4f}",
                        "Put ($)":  f"${d['put']:.4f}",
                        "Δ Call":   f"{d['call_greeks']['delta']:.4f}",
                        "Δ Put":    f"{d['put_greeks']['delta']:.4f}",
                        "Γ":        f"{d['call_greeks']['gamma']:.6f}",
                        "Θ/day":    f"{d['call_greeks']['theta']:.4f}",
                        "Vega":     f"{d['call_greeks']['vega']:.4f}",
                        "Rho":      f"{d['call_greeks']['rho']:.4f}",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                m_labels = [f"{m*100:.0f}%" for m in res["moneyness"]]
                t_labels = ["1M", "3M", "6M", "1Y", "2Y"]
                fig_iv = go.Figure(go.Surface(
                    z=res["iv_surface"] * 100,
                    x=m_labels, y=t_labels,
                    colorscale="Viridis",
                    contours=dict(z=dict(show=True, usecolormap=True)),
                ))
                fig_iv.update_layout(
                    title="Implied Volatility Surface",
                    scene=dict(xaxis_title="Moneyness",
                               yaxis_title="Tenor",
                               zaxis_title="IV (%)"),
                    template="plotly_dark", height=520,
                    paper_bgcolor="#0e1117",
                )
                st.plotly_chart(fig_iv, use_container_width=True)
            except Exception as e:
                st.error(f"Black-Scholes error: {e}")
    else:
        st.info("Enable **Black-Scholes Options** in the sidebar.")


# ── ARIMA ─────────────────────────────────────────────────────────────────────
with tab_arima:
    if do_arima:
        with st.spinner("📐 Fitting ARIMA(2,1,2) — rolling validation (~30 s)…"):
            try:
                res = run_arima(df, forecast_days)
                st.plotly_chart(
                    chart_forecast(df, res["actual"], res["predicted"],
                                   res["future"], res["model"]),
                    use_container_width=True,
                )
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("MAE",  f"${res['mae']:.2f}")
                c2.metric("RMSE", f"${res['rmse']:.2f}")
                c3.metric("MAPE", f"{res['mape']:.2f}%")
                c4.metric("AIC",  f"{res['aic']:.1f}")
                c5.metric("BIC",  f"{res['bic']:.1f}")
            except Exception as e:
                st.error(f"ARIMA error: {e}")
    else:
        st.info("Enable **ARIMA** in the sidebar. "
                "(Note: rolling validation can be slow on large datasets.)")


# ── RANDOM FOREST ─────────────────────────────────────────────────────────────
with tab_rf:
    if do_rf:
        with st.spinner("🌲 Training Random Forest & Gradient Boosting…"):
            try:
                res = run_random_forest(df, forecast_days)

                last_date  = df.index[-1]
                fut_dates  = pd.date_range(last_date + pd.Timedelta(days=1),
                                            periods=forecast_days, freq="B")
                test_dates = res["dates_test"]

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df.index[-200:],
                                          y=df["Close"].iloc[-200:].values,
                                          name="Historical",
                                          line=dict(color="#555")))
                fig.add_trace(go.Scatter(x=test_dates, y=res["actual"],
                                          name="Actual",
                                          line=dict(color="#00d4aa", width=2)))
                fig.add_trace(go.Scatter(x=test_dates, y=res["pred_rf"],
                                          name="Random Forest",
                                          line=dict(color="#f4c542", dash="dot")))
                fig.add_trace(go.Scatter(x=test_dates, y=res["pred_gb"],
                                          name="Gradient Boost",
                                          line=dict(color="#a78bfa", dash="dot")))
                fig.add_trace(go.Scatter(x=fut_dates, y=res["future_rf"],
                                          name="RF Forecast",
                                          line=dict(color="#ff4d6d", width=2)))
                fig.update_layout(template="plotly_dark", height=450,
                                   title="Random Forest vs Gradient Boosting",
                                   paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
                st.plotly_chart(fig, use_container_width=True)

                ca, cb = st.columns(2)
                with ca:
                    st.subheader("🌲 Random Forest")
                    m = res["metrics_rf"]
                    st.metric("MAE",  f"${m['mae']:.2f}")
                    st.metric("RMSE", f"${m['rmse']:.2f}")
                    st.metric("MAPE", f"{m['mape']:.2f}%")
                with cb:
                    st.subheader("⚡ Gradient Boosting")
                    m = res["metrics_gb"]
                    st.metric("MAE",  f"${m['mae']:.2f}")
                    st.metric("RMSE", f"${m['rmse']:.2f}")
                    st.metric("MAPE", f"{m['mape']:.2f}%")

                imp = res["feature_importance"]
                fig_i = go.Figure(go.Bar(
                    x=imp.values, y=imp.index, orientation="h",
                    marker=dict(color=imp.values, colorscale="Viridis"),
                ))
                fig_i.update_layout(template="plotly_dark", height=360,
                                     title="Feature Importance (Random Forest)",
                                     paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
                st.plotly_chart(fig_i, use_container_width=True)
            except Exception as e:
                st.error(f"Random Forest error: {e}")
    else:
        st.info("Enable **Random Forest / GBM** in the sidebar.")


# ── HOLT-WINTERS ──────────────────────────────────────────────────────────────
with tab_hw:
    if do_hw:
        with st.spinner("〰️ Fitting Holt-Winters model…"):
            try:
                res = run_holt_winters(df, forecast_days)
                st.plotly_chart(
                    chart_forecast(df, res["actual"], res["predicted"],
                                   res["future"], res["model"]),
                    use_container_width=True,
                )
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("MAE",       f"${res['mae']:.2f}")
                c2.metric("RMSE",      f"${res['rmse']:.2f}")
                c3.metric("MAPE",      f"{res['mape']:.2f}%")
                c4.metric("α (level)", f"{res['alpha']:.4f}")
                beta_str = f"{res['beta']:.4f}" if res["beta"] is not None else "N/A"
                c5.metric("β (trend)", beta_str)
            except Exception as e:
                st.error(f"Holt-Winters error: {e}")
    else:
        st.info("Enable **Holt-Winters** in the sidebar.")


# ── SUMMARY ───────────────────────────────────────────────────────────────────
with tab_summary:
    st.subheader("🏆 Model Reference Guide")
    st.markdown("""
    | Model | Type | Strengths | Limitations |
    |---|---|---|---|
    | **LSTM (NumPy)** | Deep Learning | Non-linear temporal patterns | Approx. gradients (output layer only) |
    | **Linear Regression** | Statistical | Fast, interpretable | Assumes linearity |
    | **Polynomial Regression** | Statistical | Captures curvature | Risk of overfitting |
    | **Ridge Regression** | Regularised | Reduces overfitting | Still linear in features |
    | **Monte Carlo** | Stochastic | Risk quantification, VaR | No directional bias |
    | **Black-Scholes** | Mathematical | Option pricing, full Greeks | Assumes constant volatility |
    | **ARIMA** | Time Series | Classical, interpretable | Slow rolling validation |
    | **Random Forest** | Ensemble ML | Robust, feature importance | No inherent temporal ordering |
    | **Gradient Boosting** | Ensemble ML | High accuracy | Sensitive to hyperparameters |
    | **Holt-Winters** | Smoothing | Trend extrapolation | Poor with sudden regime shifts |
    """)

    st.markdown("---")
    st.markdown("""
    > ⚠️ **Disclaimer:** This application is for **educational purposes only**.
    > Nothing here constitutes financial advice.
    > Past performance does not guarantee future results.
    > Always consult a qualified financial professional before making investment decisions.
    """)

    st.subheader("📥 Download Enriched Data")
    csv_data = df.to_csv().encode("utf-8")
    st.download_button(
        label=f"⬇️ Download {ticker} CSV ({len(df)} rows)",
        data=csv_data,
        file_name=f"{ticker}_enriched_{period}.csv",
        mime="text/csv",
    )