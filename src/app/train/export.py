import torch
import joblib
import os
from src.app.train.model import LSTMModel
from loguru import logger

def export_best_model(checkpoint_path, scaler, export_dir="app/model"):
    # Garante que a pasta de destino existe
    os.makedirs(export_dir, exist_ok=True)
    
    logger.info(f"Carregando pesos do checkpoint: {checkpoint_path}")
    
    # Use as mesmas configurações que o Ray Tune encontrou como as melhores
    model = LSTMModel(hidden_size=64, num_layers=2) 
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()

    # Criação do arquivo TorchScript (.pt)
    example_input = torch.rand(1, 60, 1)
    traced_model = torch.jit.trace(model, example_input)
    
    # Salvando os arquivos na pasta que a API consulta
    traced_model.save(os.path.join(export_dir, "model_trace.pt"))
    joblib.dump(scaler, os.path.join(export_dir, "scaler.pkl"))
    
    logger.success(f"Artefatos exportados para {export_dir}")