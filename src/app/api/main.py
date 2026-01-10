import os
import json
import torch
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from datetime import date, timedelta
from fastapi.middleware.cors import CORSMiddleware

from app.train.model import LSTMModel
from app.train.data_pipeline import StockDataPipeline

__app__ = "Stock Predictor API - Tech Challeng"
__version__ = "1.0.0"

app = FastAPI(
    title=__app__,
    version=__version__,
    description="API para predição de preços de fechamento de ativos utilizando modelo LSTM treinado.",
    openapi_url="/api/v1/openapi.json",
    swagger_ui_oauth2_redirect_url='/oauth2-redirect',
    swagger_ui_init_oauth={
        'usePkceWithAuthorizationCodeGrant': True,
        'clientId': f'{os.getenv("MSFT_CLIENT_ID", "")}',
    },
    docs_url="/docs",
    redoc_url=None
)

# --- MIDDLEWARE CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --- CONFIGURAÇÃO DE CAMINHOS ---
BASE_DIR = os.getcwd()
CONFIG_PATH = os.path.join(BASE_DIR, "best_config.json")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "app", "inference", "artifacts")

# Variáveis globais para o modelo e scaler
model = None
scaler = None
best_config = {}

@app.on_event("startup")
def load_ml_assets():
    """Carrega os artefatos dinamicamente ao iniciar o servidor."""
    global model, scaler, best_config
    
    try:
        print("🔍 Localizando artefatos de ML...")
        
        # 1. Ler a configuração vencedora do JSON
        if not os.path.exists(CONFIG_PATH):
            raise FileNotFoundError(f"Arquivo {CONFIG_PATH} não encontrado.")
            
        with open(CONFIG_PATH, "r") as f:
            best_config = json.load(f)
        
        # 2. Instanciar o modelo com a arquitetura do JSON
        model = LSTMModel(
            input_size=5, 
            hidden_size=best_config.get("hidden_size", 64),
            num_layers=best_config.get("num_layers", 2)
        )
        
        # 3. Carregar Pesos do Modelo
        weights_path = os.path.join(ARTIFACTS_DIR, "model_weights.pth")
        model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
        model.eval()
        
        # 4. Carregar Scaler 
        scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
        scaler = joblib.load(scaler_path)
        
        print(f"✅ API pronta! Arquitetura carregada: {best_config}")
        
    except Exception as e:
        print(f"❌ ERRO CRÍTICO NO STARTUP: {e}")

# --- ENDPOINT DE SAÚDE (HEALTHCHECK) ---
@app.get("/health")
def health_check():
    """Verifica se o modelo e o scaler estão carregados na memória."""
    status = "ok"
    assets = {
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "config": best_config
    }
    if not assets["model_loaded"] or not assets["scaler_loaded"]:
        status = "unhealthy"
    
    return {"status": status, "assets": assets}

@app.get("/")
def home():
    return {"message": "API de Predição de Ações Ativa", "main_ticker": "PETR4.SA"}

#--- ENDPOINT DE PREDIÇÃO ---
@app.get("/predict")
def predict_default():
    # Chama a lógica de predição para o ticker padrão
    return predict_ticker("PETR4.SA")

#--- ENDPOINT DE PREDIÇÃO PARA TICKER DINÂMICO ---
@app.get("/predict/{ticker}")
def predict_ticker(ticker: str):
    global model, scaler
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado no servidor.")

    try:
        ticker = ticker.upper()
        pipeline = StockDataPipeline(ticker=ticker)
        
        # Buscamos dados recentes
        end_date = (date.today() - timedelta(days=1)).isoformat()
        df_raw = pipeline.get_data("2025-06-01", end_date)
        
        if len(df_raw) < 60:
            raise ValueError(f"Dados insuficientes para {ticker}. Necessário 60 dias, obtidos {len(df_raw)}.")

        # 1. Escalonamento
        scaled_data = scaler.transform(df_raw)
        
        # 2. Preparar Janela (1, 60, 5)
        last_window = scaled_data[-60:][np.newaxis, :, :]
        input_tensor = torch.from_numpy(last_window).float()
        
        # 3. Inferência
        with torch.no_grad():
            prediction_scaled = model(input_tensor).numpy()
        
        # 4. Desnormalização (Invertendo apenas a primeira coluna: Close)
        dummy = np.zeros((1, 5))
        dummy[0, 0] = prediction_scaled[0, 0]
        prediction_final = scaler.inverse_transform(dummy)[0, 0]
        
        return {
            "ticker": ticker,
            "prediction_next_day": round(float(prediction_final), 2),
            "currency": "BRL",
            "metadata": {
                "last_close": round(float(df_raw['Close'].iloc[-1]), 2),
                "model_version": "LSTM-Optimized"
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))