import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import MLFlowLogger
import mlflow
import ray
from ray import tune
from ray.tune import report as tune_report
from ray.tune import RunConfig
from torch.utils.data import DataLoader, TensorDataset
import json
import joblib
from datetime import date, timedelta

from app.train.model import LSTMModel
from app.train.data_pipeline import StockDataPipeline

class RayLoggerCallback(pl.Callback):
    def on_validation_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        val_loss = metrics.get("ptl/val_loss")
        if val_loss is not None:
            tune_report({"ptl/val_loss": val_loss.item()})

class LSTMRegressor(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.model = LSTMModel(
            hidden_size=config.get("hidden_size", 64),
            num_layers=config.get("num_layers", 2)
        )
        self.lr = config.get("lr", 1e-3)
        self.criterion = torch.nn.MSELoss()

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = self.criterion(y_hat.squeeze(), y)
        self.log("train_loss", loss) # Log simples para monitoramento local. O MLFlow vai capturar isso
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = self.criterion(y_hat.squeeze(), y)
        self.log("ptl/val_loss", loss, on_epoch=True, prog_bar=True) # Log com prefixo ptl/ para Ray Tune. O MLFlow também vai capturar isso
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

def train_func(config):
    os.environ["RAY_TRAIN_ENABLE_V2_MIGRATION_WARNINGS"] = "0"
    
    # Criar uma pasta curta no C: para evitar o erro de MAX_PATH
    mlflow_tracking_path = "C:/mlflow_runs"
    os.makedirs(mlflow_tracking_path, exist_ok=True)
    
    # --- CONFIGURAÇÃO MLFLOW ---
    # Usamos o caminho absoluto e curto aqui para evitar problemas de path longos no Windows
    mlflow_logger = MLFlowLogger(
        experiment_name="Stock_Optimization_Ray",
        tracking_uri=f"file:///{mlflow_tracking_path}" # Caminho curto e absoluto
    )

    pipeline = StockDataPipeline(ticker="PETR4.SA")
    end_date = (date.today() - timedelta(days=1)).isoformat()
    raw_data = pipeline.get_data("2020-01-01", end_date)
    X, y, _ = pipeline.prepare_data(raw_data)
    
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).float()
    
    split = int(0.8 * len(X_tensor))
    train_loader = DataLoader(TensorDataset(X_tensor[:split], y_tensor[:split]), batch_size=32)
    val_loader = DataLoader(TensorDataset(X_tensor[split:], y_tensor[split:]), batch_size=32)

    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="cpu",
        devices=1,
        enable_checkpointing=False,
        logger=mlflow_logger, # MLFlowLogger adicionado aqui
        callbacks=[RayLoggerCallback()],
        enable_progress_bar=False,
    )
    
    model = LSTMRegressor(config)
    trainer.fit(model, train_loader, val_loader)

def run_hyperparameter_search():
    path_results = "C:/r_res"
    path_temp = "C:/r_tmp"
    os.makedirs(path_results, exist_ok=True)
    os.makedirs(path_temp, exist_ok=True)

    if ray.is_initialized():
        ray.shutdown()
    
    ray.init(_temp_dir=path_temp) 

    search_space = {
        "lr": tune.loguniform(1e-4, 1e-2),
        "hidden_size": tune.choice([32, 64]),
        "num_layers": tune.choice([1, 2])
    }

    tuner = tune.Tuner(
        tune.with_resources(train_func, resources={"cpu": 1}),
        param_space=search_space,
        tune_config=tune.TuneConfig(
            metric="ptl/val_loss",
            mode="min",
            num_samples=3,
        ),
        run_config=RunConfig(
            name="exp_final_mlflow",
            storage_path=path_results,
            verbose=1
        )
    )

    print("🚀 Iniciando busca com Ray Tune + MLflow...")
    results = tuner.fit()

    # --- LOG DO MELHOR RESULTADO NO MLFLOW ---
    best_result = results.get_best_result(metric="ptl/val_loss", mode="min")

    save_best_model(best_result.config)
    
    with mlflow.start_run(run_name="🏆_Best_Model_Summary"):
        mlflow.log_params(best_result.config)
        mlflow.log_metric("min_val_loss", best_result.metrics["ptl/val_loss"])
        print("\n✅ Melhor config salva no MLflow")

    print("\n" + "="*30)
    print(f"🏆 Melhor Loss: {best_result.metrics['ptl/val_loss']:.6f}")
    print(f"Config: {best_result.config}")
    print("="*30)

    with open("best_config.json", "w") as f:
        json.dump(best_result.config, f)

def save_best_model(best_config):
    """
    Treina o modelo final com os melhores parâmetros e salva os artefatos.
    """
    print("\n" + "═"*50)
    print("🎯 INICIANDO TREINO DO MODELO FINAL (PRODUÇÃO)")
    print("═"*50)

    # 1. Preparação dos Dados (mesma lógica do pipeline)
    pipeline = StockDataPipeline(ticker="PETR4.SA")
    
    end_date = (date.today() - timedelta(days=1)).isoformat()
    raw_data = pipeline.get_data("2020-01-01", end_date)
    X, y, scaler = pipeline.prepare_data(raw_data) 
    
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).float()
    
    train_loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=32, shuffle=False)

    # 2. Inicialização do Modelo com a melhor config
    # NUsamos os parâmetros vindos do 'best_config'
    model_lightning = LSTMRegressor(best_config)
    
    # 3. Treino rápido de finalização
    trainer = pl.Trainer(
        max_epochs=10, 
        accelerator="cpu",
        enable_checkpointing=False,
        logger=False 
    )
    trainer.fit(model_lightning, train_loader)

    # 4. Caminho de salvamento
    artifacts_path = os.path.join("app", "inference", "artifacts")
    os.makedirs(artifacts_path, exist_ok=True)

    # 5. Salvando Pesos e Scaler
    model_file = os.path.join(artifacts_path, "model_weights.pth")
    scaler_file = os.path.join(artifacts_path, "scaler.pkl")

    # Salvamos apenas o state_dict do modelo interno (LSTMModel) 
    # para a API carregar sem depender do PyTorch Lightning
    torch.save(model_lightning.model.state_dict(), model_file)
    joblib.dump(scaler, scaler_file)

    print(f"✅ Artefatos de produção salvos em: {artifacts_path}")
    print("═"*50 + "\n")        

if __name__ == "__main__":
    run_hyperparameter_search()