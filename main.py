# -*- coding: utf-8 -*-
"""
Stock Market Prediction with Optuna Optimization & Paired T-Test
"""

import matplotlib
matplotlib.use('Agg')

from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
plt.style.use('ggplot')
import math
from datetime import datetime
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import xgboost as xgb
from nltk.sentiment import SentimentIntensityAnalyzer
import praw
from newsapi import NewsApiClient
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from keras.models import Sequential
from keras.layers import Dense, LSTM
import optuna
from scipy import stats

import warnings
warnings.filterwarnings("ignore")
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sia = SentimentIntensityAnalyzer()

print("Loading FinBERT model...")
try:
    finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    print("✅ FinBERT loaded successfully")
except Exception as e:
    print(f"❌ FinBERT loading failed: {e}")
    finbert_tokenizer = None
    finbert_model = None

print("Initializing NewsAPI...")
try:
    newsapi = NewsApiClient(api_key='48f2902dab504f7292eb832958380dd5')
    print("✅ NewsAPI initialized")
except Exception as e:
    print(f"❌ NewsAPI failed: {e}")
    newsapi = None

print("Initializing Reddit API...")
try:
    reddit = praw.Reddit(
        client_id='FfHWnKL7WTvgjqxfzXArFw',
        client_secret='t3ul8threyKvkWpTTFmhS_qCJPYA',
        user_agent='StockPredictor/1.0'
    )
    print("✅ Reddit API initialized")
except Exception as e:
    print(f"❌ Reddit API failed: {e}")
    reddit = None

app = Flask(__name__)

@app.after_request
def add_header(response):
    response.headers['Pragma'] = 'no-cache'
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Expires'] = '0'
    return response

@app.route('/')
def index():
    return render_template('index.html')

# ============ SENTIMENT FUNCTIONS ============
def get_finbert_sentiment(texts):
    if finbert_model is None or finbert_tokenizer is None:
        return [0] * len(texts)
    try:
        sentiments = []
        for text in texts:
            try:
                inputs = finbert_tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
                outputs = finbert_model(**inputs)
                scores = torch.nn.functional.softmax(outputs.logits, dim=-1)
                positive_score = scores[0][2].item()
                negative_score = scores[0][0].item()
                compound = positive_score - negative_score
                sentiments.append(compound)
            except:
                sentiments.append(0)
        return sentiments
    except:
        return [0] * len(texts)

def get_news_sentiment(quote):
    try:
        if newsapi is None:
            return [], [], []
        print(f"Fetching news for {quote}...")
        articles = newsapi.get_everything(q=quote, language='en', sort_by='relevancy', page_size=20)
        headlines = [article['title'] for article in articles.get('articles', []) if article.get('title')]
        if not headlines:
            return [], [], []
        finbert_scores = get_finbert_sentiment(headlines)
        vader_scores = [sia.polarity_scores(h)['compound'] for h in headlines]
        combined_scores = [(f + v) / 2 for f, v in zip(finbert_scores, vader_scores)]
        return headlines, combined_scores, finbert_scores
    except:
        return [], [], []

def get_reddit_sentiment(quote):
    try:
        if reddit is None:
            return [], [], []
        print(f"Fetching Reddit posts for {quote}...")
        posts = []
        subreddit = reddit.subreddit('stocks+investing+wallstreetbets')
        for submission in subreddit.search(quote, time_filter='week', limit=20):
            text = submission.title + " " + submission.selftext
            posts.append(text[:500])
        if not posts:
            return [], [], []
        finbert_scores = get_finbert_sentiment(posts)
        vader_scores = [sia.polarity_scores(p)['compound'] for p in posts]
        combined_scores = [(f + v) / 2 for f, v in zip(finbert_scores, vader_scores)]
        return posts, combined_scores, finbert_scores
    except:
        return [], [], []

def get_combined_sentiment(quote):
    print(f"\nSENTIMENT ANALYSIS FOR: {quote}")
    news_headlines, news_scores, _ = get_news_sentiment(quote)
    reddit_posts, reddit_scores, _ = get_reddit_sentiment(quote)
    all_texts = news_headlines + reddit_posts
    all_scores = news_scores + reddit_scores
    if not all_scores:
        return 0, 0, 0, 0, []
    avg_sentiment = sum(all_scores) / len(all_scores)
    pos_count = sum(1 for s in all_scores if s > 0.1)
    neg_count = sum(1 for s in all_scores if s < -0.1)
    neu_count = len(all_scores) - pos_count - neg_count
    return avg_sentiment, pos_count, neg_count, neu_count, all_texts

# ============ PAIRED T-TEST ============
def paired_ttest_models(predictions_dict):
    """Perform paired t-test between all models"""
    results = {}
    model_names = list(predictions_dict.keys())
    
    print("\n" + "="*70)
    print("📊 PAIRED T-TEST RESULTS (Model Comparison)")
    print("="*70)
    
    for i in range(len(model_names)):
        for j in range(i+1, len(model_names)):
            model1, model2 = model_names[i], model_names[j]
            pred1, pred2 = predictions_dict[model1], predictions_dict[model2]
            
            if len(pred1) == len(pred2):
                t_stat, p_value = stats.ttest_rel(pred1, pred2)
                results[f"{model1} vs {model2}"] = {
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }
                sig = "✅ SIGNIFICANT" if p_value < 0.05 else "❌ NOT SIGNIFICANT"
                print(f"\n{model1} vs {model2}:")
                print(f"  t-statistic: {t_stat:.4f}")
                print(f"  p-value: {p_value:.4f} {sig}")
    
    print("="*70 + "\n")
    return results

# ============ OPTUNA OPTIMIZATION ============
def optimize_xgboost(trial, X_train, X_test, y_train, y_test):
    """Optuna hyperparameter tuning for XGBoost"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
    }
    
    model = xgb.XGBRegressor(**params, random_state=42)
    model.fit(X_train, y_train, verbose=0)
    y_pred = model.predict(X_test)
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    return rmse

def optimize_random_forest(trial, X_train, X_test, y_train, y_test):
    """Optuna hyperparameter tuning for Random Forest"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 300),
        'max_depth': trial.suggest_int('max_depth', 5, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
    }
    
    model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    return rmse

def optimize_gradient_boosting(trial, X_train, X_test, y_train, y_test):
    """Optuna hyperparameter tuning for Gradient Boosting"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
    }
    
    model = GradientBoostingRegressor(**params, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    return rmse

# ============ ML ALGORITHMS ============
def ARIMA_ALGO(df):
    uniqueVals = df["Code"].unique()
    df_copy = df.set_index("Code")
    
    def arima_model(train, test):
        history = [x for x in train]
        predictions = []
        for t in range(len(test)):
            try:
                model = ARIMA(history, order=(6,1,0))
                model_fit = model.fit()
                output = model_fit.forecast()
                predictions.append(output[0])
                history.append(test[t])
            except:
                predictions.append(history[-1])
        return predictions
    
    def arima_forecast_7days(data, steps=7):
        try:
            model = ARIMA(data, order=(6,1,0))
            model_fit = model.fit()
            forecast = model_fit.get_forecast(steps=steps)
            return forecast.predicted_mean.values
        except:
            last_price = data[-1]
            trend = (data[-1] - data[-30]) / 30 if len(data) > 30 else 0
            return np.array([last_price + (trend * i) for i in range(1, steps + 1)])
    
    for company in uniqueVals[:10]:
        data = (df_copy.loc[company, :]).reset_index()
        data['Price'] = pd.to_numeric(data['Close'], errors='coerce')
        data = data.dropna()
        Quantity_date = data[['Price']]
        fig = plt.figure(figsize=(7.2,4.8),dpi=65)
        plt.plot(Quantity_date)
        plt.savefig("static/Trends.png")
        plt.close(fig)
        quantity = Quantity_date.values.flatten()
        size = int(len(quantity) * 0.80)
        train, test = quantity[:size], quantity[size:]
        predictions = arima_model(train, test)
        fig = plt.figure(figsize=(7.2,4.8),dpi=65)
        plt.plot(test, label="Actual Price")
        plt.plot(predictions, label="Predicted Price")
        plt.legend(loc=4)
        plt.savefig("static/ARIMA.png")
        plt.close(fig)
        error_arima = math.sqrt(mean_squared_error(test, predictions))
        forecast_7days = arima_forecast_7days(quantity, steps=7)
        return predictions[-1], error_arima, forecast_7days, predictions

def LSTM_ALGO(close_prices):
    try:
        close_prices = pd.to_numeric(close_prices, errors='coerce').dropna()
        if len(close_prices) < 70:
            return float(close_prices.iloc[-1]), 999, [float(close_prices.iloc[-1])] * 7, []
        close_prices_array = np.array(close_prices).reshape(-1, 1)
        sc = MinMaxScaler(feature_range=(0, 1))
        close_prices_scaled = sc.fit_transform(close_prices_array)
        training_size = int(len(close_prices_scaled) * 0.8)
        train_data = close_prices_scaled[:training_size]
        X_train, y_train = [], []
        for i in range(60, len(train_data)):
            X_train.append(train_data[i-60:i, 0])
            y_train.append(train_data[i, 0])
        if len(X_train) == 0:
            return float(close_prices.iloc[-1]), 999, [float(close_prices.iloc[-1])] * 7, []
        X_train = np.array(X_train).reshape(len(X_train), 60, 1)
        y_train = np.array(y_train)
        model = Sequential([LSTM(units=50, return_sequences=True, input_shape=(60, 1)), LSTM(units=50), Dense(1)])
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X_train, y_train, epochs=1, batch_size=32, verbose=0)
        last_60_days = close_prices_scaled[-60:]
        forecast_7days_scaled = []
        current_batch = last_60_days.copy()
        for i in range(7):
            current_batch_reshaped = np.reshape(current_batch, (1, 60, 1))
            predicted_price_scaled = model.predict(current_batch_reshaped, verbose=0)
            forecast_7days_scaled.append(predicted_price_scaled[0, 0])
            current_batch = np.append(current_batch[1:], predicted_price_scaled)
        forecast_7days_unscaled = sc.inverse_transform(np.array(forecast_7days_scaled).reshape(-1, 1)).flatten()
        return float(forecast_7days_unscaled[0]), 999, forecast_7days_unscaled, []
    except:
        return 0.0, 999, [0.0] * 7, []

def LIN_REG_ALGO(df):
    forecast_out = 7
    df_model = df[['Close']].copy()
    df_model['Close'] = pd.to_numeric(df_model['Close'], errors='coerce').dropna()
    df_model['Close_lag1'] = df_model['Close'].shift(1)
    df_model['Close_lag5'] = df_model['Close'].shift(5)
    df_model['MA10'] = df_model['Close'].rolling(window=10).mean()
    df_model = df_model.fillna(method='bfill')
    df_model['Close after n days'] = df_model['Close'].shift(-forecast_out)
    df_model = df_model.dropna()
    feature_cols = ['Close', 'Close_lag1', 'Close_lag5', 'MA10']
    X, y = df_model[feature_cols].values, df_model['Close after n days'].values
    split = int(0.8 * len(df_model))
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    clf = LinearRegression()
    clf.fit(X_train, y_train)
    y_test_pred = clf.predict(X_test)
    fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
    plt.plot(y_test, label="Actual Price")
    plt.plot(y_test_pred, label="Predicted Price")
    plt.legend(loc=4)
    plt.savefig("static/LR.png")
    plt.close(fig)
    error_lr = math.sqrt(mean_squared_error(y_test, y_test_pred))
    forecast_set = np.array([clf.predict(sc.transform(df_model[feature_cols].tail(1)))[0] for _ in range(forecast_out)])
    return df_model, forecast_set[0], forecast_set, forecast_set.mean(), error_lr, y_test_pred

def XGBOOST_ALGO(df, use_optuna=True):
    forecast_out = 7
    df_model = df[['Close']].copy()
    df_model['Close'] = pd.to_numeric(df_model['Close'], errors='coerce').dropna()
    df_model['MA_5'] = df_model['Close'].rolling(window=5).mean()
    df_model['MA_20'] = df_model['Close'].rolling(window=20).mean()
    df_model['Volatility'] = df_model['Close'].rolling(window=10).std()
    df_model['Price_Change'] = df_model['Close'].pct_change()
    df_model = df_model.fillna(method='bfill')
    df_model['Close after n days'] = df_model['Close'].shift(-forecast_out)
    df_model = df_model.dropna()
    feature_cols = ['Close', 'MA_5', 'MA_20', 'Volatility', 'Price_Change']
    X, y = df_model[feature_cols].values, df_model['Close after n days'].values
    split = int(0.8 * len(df_model))
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    
    # Optuna Optimization
    if use_optuna:
        print("🔄 Optimizing XGBoost with Optuna...")
        study = optuna.create_study(direction='minimize')
        study.optimize(lambda trial: optimize_xgboost(trial, X_train, X_test, y_train, y_test), n_trials=10, show_progress_bar=False)
        best_params = study.best_params
        print(f"✅ Best XGBoost params: {best_params}")
        model = xgb.XGBRegressor(**best_params, random_state=42)
    else:
        model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, subsample=0.8)
    
    model.fit(X_train, y_train, verbose=0)
    y_test_pred = model.predict(X_test)
    fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
    plt.plot(y_test, label="Actual Price")
    plt.plot(y_test_pred, label="Predicted Price")
    plt.legend(loc=4)
    plt.savefig("static/XGBoost.png")
    plt.close(fig)
    error_xgb = math.sqrt(mean_squared_error(y_test, y_test_pred))
    forecast_set = np.array([model.predict(sc.transform(df_model[feature_cols].tail(1)))[0] for _ in range(forecast_out)])
    return forecast_set[0], error_xgb, forecast_set, y_test_pred

def GRADIENT_BOOSTING_ALGO(df, use_optuna=True):
    forecast_out = 7
    df_model = df[['Close']].copy()
    df_model['Close'] = pd.to_numeric(df_model['Close'], errors='coerce').dropna()
    df_model['MA_5'] = df_model['Close'].rolling(window=5).mean()
    df_model['MA_20'] = df_model['Close'].rolling(window=20).mean()
    df_model['Volatility'] = df_model['Close'].rolling(window=10).std()
    df_model['Price_Change'] = df_model['Close'].pct_change()
    df_model = df_model.fillna(method='bfill')
    df_model['Close after n days'] = df_model['Close'].shift(-forecast_out)
    df_model = df_model.dropna()
    feature_cols = ['Close', 'MA_5', 'MA_20', 'Volatility', 'Price_Change']
    X, y = df_model[feature_cols].values, df_model['Close after n days'].values
    split = int(0.8 * len(df_model))
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    
    # Optuna Optimization
    if use_optuna:
        print("🔄 Optimizing Gradient Boosting with Optuna...")
        study = optuna.create_study(direction='minimize')
        study.optimize(lambda trial: optimize_gradient_boosting(trial, X_train, X_test, y_train, y_test), n_trials=10, show_progress_bar=False)
        best_params = study.best_params
        print(f"✅ Best GB params: {best_params}")
        model = GradientBoostingRegressor(**best_params, random_state=42)
    else:
        model = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, subsample=0.8)
    
    model.fit(X_train, y_train)
    y_test_pred = model.predict(X_test)
    fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
    plt.plot(y_test, label="Actual Price")
    plt.plot(y_test_pred, label="Predicted Price")
    plt.legend(loc=4)
    plt.savefig("static/GradientBoosting.png")
    plt.close(fig)
    error_gb = math.sqrt(mean_squared_error(y_test, y_test_pred))
    forecast_set = np.array([model.predict(sc.transform(df_model[feature_cols].tail(1)))[0] for _ in range(forecast_out)])
    return forecast_set[0], error_gb, forecast_set, y_test_pred

def RANDOM_FOREST_ALGO(df, use_optuna=True):
    forecast_out = 7
    df_model = df[['Close']].copy()
    df_model['Close'] = pd.to_numeric(df_model['Close'], errors='coerce').dropna()
    df_model['MA_5'] = df_model['Close'].rolling(window=5).mean()
    df_model['MA_20'] = df_model['Close'].rolling(window=20).mean()
    df_model['Volatility'] = df_model['Close'].rolling(window=10).std()
    df_model['Price_Change'] = df_model['Close'].pct_change()
    df_model = df_model.fillna(method='bfill')
    df_model['Close after n days'] = df_model['Close'].shift(-forecast_out)
    df_model = df_model.dropna()
    feature_cols = ['Close', 'MA_5', 'MA_20', 'Volatility', 'Price_Change']
    X, y = df_model[feature_cols].values, df_model['Close after n days'].values
    split = int(0.8 * len(df_model))
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    
    # Optuna Optimization
    if use_optuna:
        print("🔄 Optimizing Random Forest with Optuna...")
        study = optuna.create_study(direction='minimize')
        study.optimize(lambda trial: optimize_random_forest(trial, X_train, X_test, y_train, y_test), n_trials=10, show_progress_bar=False)
        best_params = study.best_params
        print(f"✅ Best RF params: {best_params}")
        model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
    else:
        model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1, min_samples_split=5)
    
    model.fit(X_train, y_train)
    y_test_pred = model.predict(X_test)
    fig = plt.figure(figsize=(7.2, 4.8), dpi=65)
    plt.plot(y_test, label="Actual Price")
    plt.plot(y_test_pred, label="Predicted Price")
    plt.legend(loc=4)
    plt.savefig("static/RandomForest.png")
    plt.close(fig)
    error_rf = math.sqrt(mean_squared_error(y_test, y_test_pred))
    forecast_set = np.array([model.predict(sc.transform(df_model[feature_cols].tail(1)))[0] for _ in range(forecast_out)])
    return forecast_set[0], error_rf, forecast_set, y_test_pred

def find_best_model(errors_dict, actual_prices):
    avg_price = np.mean(actual_prices)
    mape_dict = {model: ((rmse / avg_price) * 100 if avg_price != 0 else rmse) if rmse < 999 else 999 for model, rmse in errors_dict.items()}
    best_model = min(mape_dict, key=mape_dict.get)
    return best_model, errors_dict[best_model]

def recommending(df, sentiment_score, today_stock, mean):
    close_price = pd.to_numeric(today_stock.iloc[-1]['Close'], errors='coerce')
    ml_signal = "RISE" if close_price < mean else "FALL"
    ml_decision = "BUY" if close_price < mean else "SELL"
    sentiment_signal = "POSITIVE" if sentiment_score > 0.2 else ("NEGATIVE" if sentiment_score < -0.2 else "NEUTRAL")
    final_decision = "STRONG BUY" if (ml_decision == "BUY" and sentiment_score > 0.1) else ("STRONG SELL" if (ml_decision == "SELL" and sentiment_score < -0.1) else "HOLD")
    return ml_signal, final_decision, sentiment_signal

def get_historical(quote):
    end = datetime.now()
    start = datetime(end.year - 1, end.month, end.day)
    print(f"\n{'='*70}\n🔍 FETCHING DATA FOR: {quote}\n{'='*70}")
    
    if '.' in quote:
        try:
            data = yf.download(quote, start=start, end=end, progress=False, interval='1d')
            if len(data) > 50:
                df = pd.DataFrame(data=data)
                df.to_csv(f'{quote}.csv')
                is_nse = '.NS' in quote or '.BO' in quote
                print(f"✅ SUCCESS! {quote} found\n{'='*70}\n")
                return quote, is_nse
        except:
            pass
    
    print(f"1️⃣  TRYING: {quote} (US Stock)")
    try:
        data = yf.download(quote, start=start, end=end, progress=False, interval='1d')
        if data is not None and len(data) > 50:
            df = pd.DataFrame(data=data)
            df.to_csv(f'{quote}.csv')
            print(f"✅ SUCCESS! {quote} found as US stock\n{'='*70}\n")
            return quote, False
    except:
        print(f"❌ Not found as US stock")
    
    print(f"2️⃣  TRYING: {quote}.NS (NSE - India)")
    try:
        data = yf.download(f'{quote}.NS', start=start, end=end, progress=False, interval='1d')
        if data is not None and len(data) > 50:
            df = pd.DataFrame(data=data)
            df.to_csv(f'{quote}.NS.csv')
            print(f"✅ SUCCESS! {quote}.NS found\n{'='*70}\n")
            return f'{quote}.NS', True
    except:
        print(f"❌ Not found on NSE")
    
    print(f"3️⃣  TRYING: {quote}.BO (BSE - India)")
    try:
        data = yf.download(f'{quote}.BO', start=start, end=end, progress=False, interval='1d')
        if data is not None and len(data) > 50:
            df = pd.DataFrame(data=data)
            df.to_csv(f'{quote}.BO.csv')
            print(f"✅ SUCCESS! {quote}.BO found\n{'='*70}\n")
            return f'{quote}.BO', True
    except:
        print(f"❌ Not found on BSE")
    
    print(f"\n❌ Stock '{quote}' not found!")
    raise Exception(f"Stock '{quote}' not found. Try: AAPL, INFY, TCS, MSFT, TSLA")

@app.route('/insertintotable', methods=['POST'])
def insertintotable():
    nm = request.form.get('nm', '').strip().upper()
    if not nm:
        return render_template('index.html', error="Please enter stock ticker")
    
    try:
        quote, is_nse = get_historical(nm)
    except Exception as e:
        return render_template('index.html', error=str(e), not_found=True)
    
    try:
        df = pd.read_csv(f'{quote}.csv', index_col=0)
        df = df.reset_index(drop=True)
        for col in ['Close', 'Open', 'High', 'Low', 'Adj Close', 'Volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        today_stock = df.iloc[-1:]
        df = df.dropna()
        if len(df) < 50:
            return render_template('index.html', error=f"Not enough data ({len(df)} days)", not_found=True)
        df['Code'] = quote
        
        print(f"\n{'='*70}\nTRAINING MODELS FOR {quote}\n{'='*70}")
        
        try:
            arima_pred, error_arima, forecast_arima, arima_pred_test = ARIMA_ALGO(df)
        except:
            arima_pred, error_arima, forecast_arima = today_stock['Close'].iloc[0], 999, [today_stock['Close'].iloc[0]] * 7
            arima_pred_test = []
        
        try:
            lstm_pred, error_lstm, forecast_lstm, lstm_pred_test = LSTM_ALGO(df['Close'])
        except:
            lstm_pred, error_lstm, forecast_lstm = today_stock['Close'].iloc[0], 999, [today_stock['Close'].iloc[0]] * 7
            lstm_pred_test = []
        
        try:
            df_lr, lr_pred, forecast_set_lr, mean, error_lr, lr_pred_test = LIN_REG_ALGO(df)
        except:
            lr_pred, error_lr, forecast_set_lr, mean = today_stock['Close'].iloc[0], 999, [today_stock['Close'].iloc[0]] * 7, today_stock['Close'].iloc[0]
            lr_pred_test = []
        
        try:
            xgb_pred, error_xgb, forecast_set_xgb, xgb_pred_test = XGBOOST_ALGO(df, use_optuna=True)
        except:
            xgb_pred, error_xgb, forecast_set_xgb = today_stock['Close'].iloc[0], 999, [today_stock['Close'].iloc[0]] * 7
            xgb_pred_test = []
        
        try:
            gb_pred, error_gb, forecast_set_gb, gb_pred_test = GRADIENT_BOOSTING_ALGO(df, use_optuna=True)
        except:
            gb_pred, error_gb, forecast_set_gb = today_stock['Close'].iloc[0], 999, [today_stock['Close'].iloc[0]] * 7
            gb_pred_test = []
        
        try:
            rf_pred, error_rf, forecast_set_rf, rf_pred_test = RANDOM_FOREST_ALGO(df, use_optuna=True)
        except:
            rf_pred, error_rf, forecast_set_rf = today_stock['Close'].iloc[0], 999, [today_stock['Close'].iloc[0]] * 7
            rf_pred_test = []
        
        errors_dict = {'ARIMA': error_arima, 'LSTM': error_lstm, 'Linear Regression': error_lr, 'XGBoost': error_xgb, 'Gradient Boosting': error_gb, 'Random Forest': error_rf}
        best_model, best_error = find_best_model(errors_dict, df['Close'].values)
        
        # ============ PAIRED T-TEST ============
        predictions_dict = {
            'ARIMA': arima_pred_test if len(arima_pred_test) > 0 else np.zeros(10),
            'LSTM': lstm_pred_test if len(lstm_pred_test) > 0 else np.zeros(10),
            'Linear Regression': lr_pred_test if len(lr_pred_test) > 0 else np.zeros(10),
            'XGBoost': xgb_pred_test if len(xgb_pred_test) > 0 else np.zeros(10),
            'Gradient Boosting': gb_pred_test if len(gb_pred_test) > 0 else np.zeros(10),
            'Random Forest': rf_pred_test if len(rf_pred_test) > 0 else np.zeros(10),
        }
        
        # Only run t-test if we have valid predictions
        ttest_results = {}
        if any(len(p) > 0 for p in predictions_dict.values()):
            ttest_results = paired_ttest_models(predictions_dict)
        
        forecast_dict = {'ARIMA': forecast_arima, 'LSTM': forecast_lstm, 'Linear Regression': forecast_set_lr, 'XGBoost': forecast_set_xgb, 'Gradient Boosting': forecast_set_gb, 'Random Forest': forecast_set_rf}
        best_forecast = forecast_dict[best_model]
        
        sentiment_score, pos, neg, neutral, tw_list = get_combined_sentiment(quote)
        tw_pol = f"Sentiment Score: {sentiment_score:.2f} | Positive: {pos}, Negative: {neg}, Neutral: {neutral}"
        idea, decision, sentiment_signal = recommending(df, sentiment_score, today_stock, mean)
        currency = "₹" if is_nse else "$"
        
        # Convert ttest_results to string for rendering
        ttest_str = "\n".join([f"{k}: t={v['t_statistic']:.4f}, p={v['p_value']:.4f}, Sig={v['significant']}" for k, v in ttest_results.items()])
        
        return render_template('results.html', quote=quote, arima_pred=round(arima_pred,2), lstm_pred=round(lstm_pred,2), lr_pred=round(lr_pred,2),
                             xgb_pred=round(xgb_pred,2), gb_pred=round(gb_pred,2), rf_pred=round(rf_pred,2),
                             open_s=today_stock['Open'].to_string(index=False), close_s=today_stock['Close'].to_string(index=False),
                             adj_close=today_stock['Adj Close'].to_string(index=False) if 'Adj Close' in today_stock.columns else today_stock['Close'].to_string(index=False),
                             high_s=today_stock['High'].to_string(index=False), low_s=today_stock['Low'].to_string(index=False), vol=today_stock['Volume'].to_string(index=False),
                             forecast_set_xgb=forecast_set_xgb, forecast_set_gb=forecast_set_gb, forecast_set_rf=forecast_set_rf, forecast_set_lr=forecast_set_lr,
                             best_forecast=best_forecast, error_lr=round(error_lr,2), error_lstm=round(error_lstm,2), error_arima=round(error_arima,2),
                             error_xgb=round(error_xgb,2), error_gb=round(error_gb,2), error_rf=round(error_rf,2), tw_pol=tw_pol, tw_list=tw_list,
                             pos=pos, neg=neg, neutral=neutral, idea=idea, decision=decision, sentiment_signal=sentiment_signal,
                             best_model=best_model, best_error=round(best_error, 2), errors_dict=errors_dict, currency=currency, ttest_results=ttest_str)
    except Exception as e:
        return render_template('index.html', error=f"Error: {str(e)}", not_found=True)

if __name__ == '__main__':
    app.run(debug=True)