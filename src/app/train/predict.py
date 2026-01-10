import torch
import numpy as np
import matplotlib.pyplot as plt
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import joblib
import os
import json
from datetime import date, timedelta

from app.train.model import LSTMModel
from app.train.data_pipeline import StockDataPipeline
from app.train.train import LSTMRegressor 


def run_prediction(ticker="PETR4.SA"):
    # 1. CARREGAR A CONFIGURAÇÃO VENCEDORA
    config_path = "best_config.json"
    if not os.path.exists(config_path):
        raise FileNotFoundError("❌ O arquivo best_config.json não foi encontrado. Rode o treino primeiro!")

    with open(config_path, "r") as f:
        best_config = json.load(f)
    
    print(f"⚙️ Carregando configuração: {best_config}")

    # 2. DEFINIR CAMINHOS DOS ARTEFATOS
    artifacts_dir = os.path.join("app", "inference", "artifacts")
    model_weights_path = os.path.join(artifacts_dir, "model_weights.pth")
    scaler_path = os.path.join(artifacts_dir, "scaler.pkl")

    num_features = 5 # 'Close', 'Volume', 'RSI_14', 'EMA_20', 'EMA_50'

    # 3. INSTANCIAR MODELO COM A ARQUITETURA DINÂMICA
    # hidden_size e num_layers diretamente do JSON
    model = LSTMModel(
        input_size= num_features, # 'Close', 'Volume', 'RSI_14', 'EMA_20', 'EMA_50'
        hidden_size=best_config.get("hidden_size", 64),
        num_layers=best_config.get("num_layers", 2)
    )

    # 4. CARREGAR PESOS E SCALER
    try:
        model.load_state_dict(torch.load(model_weights_path))
        model.eval()
        scaler = joblib.load(scaler_path)
        print("✅ Pesos e Scaler carregados com sucesso!")
    except Exception as e:
        print(f"❌ Erro ao carregar artefatos: {e}")
        return
 
    
    # 2. PREPARAÇÃO DOS DADOS
    pipeline = StockDataPipeline(ticker=ticker)
    # Período de 2 anos para garantir dados suficientes para as Médias Móveis
    end_date = (date.today() - timedelta(days=1)).isoformat()
    raw_data = pipeline.get_data("2024-01-01", end_date)
    X, y, scaler = pipeline.prepare_data(raw_data)
    
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).float()
    
    # 3. TREINAMENTO DO MODELO FINAL
    model = LSTMRegressor(best_config)
    train_loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=32)
    
    trainer = pl.Trainer(max_epochs=20, accelerator="cpu", enable_checkpointing=False)
    trainer.fit(model, train_loader)

    # 4. INFERÊNCIA
    model.eval()
    with torch.no_grad():
        # Pegamos os últimos 60 dias para o gráfico
        test_inputs = X_tensor[-60:]
        preds_scaled = model.model(test_inputs).numpy()
        real_scaled = y[-60:]

    # 5. DESNORMALIZAÇÃO DAS PREVISÕES
    # Matrizes vazias (zeros) com a mesma forma dos dados de treino (60 linhas, 5 colunas)
    preds_dummy = np.zeros((len(preds_scaled), num_features))
    real_dummy = np.zeros((len(real_scaled), num_features))

    # Valores escalonados na primeira coluna (índice 0), que é o 'Close'
    preds_dummy[:, 0] = preds_scaled.flatten()
    real_dummy[:, 0] = real_scaled.flatten()

    # Desnormalização usando o scaler carregado
    preds_final = scaler.inverse_transform(preds_dummy)[:, 0]
    real_final = scaler.inverse_transform(real_dummy)[:, 0]

    # Cálculo de métricas
    mae = mean_absolute_error(real_final, preds_final)
    rmse = np.sqrt(mean_squared_error(real_final, preds_final))
    mape = mean_absolute_percentage_error(real_final, preds_final)

    print("\n" + "="*30)
    print("📊 MÉTRICAS DE DESEMPENHO")
    print(f"Ticker: {ticker}")
    print(f"MAE (Erro Médio): R$ {mae:.2f}")
    print(f"RMSE (Desvio): R$ {rmse:.2f}")    
    print(f"MAPE (Erro Percentual Médio): {mape * 100:.2f}%")
    print(f"MAPE (Erro Percentual Médio): {mape:.2f}%")
    print("="*30)

    # SALVANDO PARA A API
    # Definindo o caminho da pasta de inferência
    save_path = os.path.join("app", "inference", "artifacts")
    # Garante que a pasta existe (caso ela não tenha sido criada ainda)
    os.makedirs(save_path, exist_ok=True)

    print("💾 Salvando modelo e scaler...")
    print(f"💾 Salvando artefatos em: {save_path}")
    torch.save(model.model.state_dict(), os.path.join(save_path, "model_weights.pth"))
    joblib.dump(scaler, os.path.join(save_path, "scaler.pkl"))
    print("✅ Tudo pronto para o Deploy!")

    # 6. VISUALIZAÇÃO
    plt.figure(figsize=(12, 6))
    plt.plot(real_final, label="Preço Real (PETR4)", color="blue", linewidth=2)
    plt.plot(preds_final, label="Preço Previsto (LSTM + TA)", color="red", linestyle="--", linewidth=2)
    plt.title(f"Previsão {ticker} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
    plt.title(f"Previsão Otimizada com Indicadores Técnicos: {ticker}")
    plt.xlabel("Últimos 60 dias úteis")
    plt.ylabel("Preço de Fechamento (R$)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    run_prediction()