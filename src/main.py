import argparse
import sys
import os

# Garante que o Python encontre a pasta 'app' mesmo executando da raiz
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.train.train import run_hyperparameter_search
from app.train.predict import run_prediction

def main():
    parser = argparse.ArgumentParser(description="Pipeline de Predição de Ações - Tech Challenge")
    
    # Adiciona argumentos para o usuário escolher a ação
    parser.add_argument(
        "--mode", 
        type=str, 
        choices=["tune", "predict"], 
        default="predict",
        help="Escolha 'tune' para busca de hiperparâmetros ou 'predict' para o gráfico final."
    )

    args = parser.parse_args()

    if args.mode == "tune":
        print("🚀 Iniciando Otimização de Hiperparâmetros (Ray Tune)...")
        run_hyperparameter_search()
    
    elif args.mode == "predict":
        print("📈 Iniciando Treinamento Final e Predição...")
        run_prediction()

if __name__ == "__main__":
    main()