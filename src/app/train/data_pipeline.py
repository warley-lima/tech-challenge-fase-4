import yfinance as yf
import pandas as pd
import pandas_ta as ta
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from loguru import logger
import os


logger.add("app/logs/data_pipeline.log", rotation="10 MB")
class StockDataPipeline:
    def __init__(self, ticker, window_size=60):
        self.ticker = ticker
        self.window_size = window_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        # Metricas usadas no modelo
        self.features = ['Close', 'Volume', 'RSI_14', 'EMA_20', 'EMA_50']

    def get_data(self, start_date, end_date):
        print(f"Baixando dados para {self.ticker}...")
        df = yf.download(self.ticker, start=start_date, end=end_date)
        
        # --- CORREÇÃO PARA MULTIINDEX ---
        # Se as colunas forem um MultiIndex (comum em versões novas do yfinance), 
        # nós pegamos apenas o primeiro nível (Close, Open, etc.)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        
        df.ta.rsi(length=14, append=True) 
        df.ta.ema(length=20, append=True) 
        df.ta.ema(length=50, append=True)
        
        df.dropna(inplace=True)
        
        return df[self.features]

    def prepare_data(self, df):
        # Escalonamos todas as colunas selecionadas
        scaled_data = self.scaler.fit_transform(df)
        
        X, y = [], []
        for i in range(self.window_size, len(scaled_data)):
            # X: Janela de 60 dias com todas as 5 colunas
            X.append(scaled_data[i-self.window_size:i])
            # y: Apenas o 'Close' (índice 0) do dia atual para prever
            y.append(scaled_data[i, 0])
            
        return np.array(X), np.array(y), self.scaler