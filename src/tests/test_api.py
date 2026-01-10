import requests
import json

def consultar_previsao():
    # Endereço local onde a API está rodando
    URL = "http://127.0.0.1:8000/predict"
    
    print("🚀 Solicitando previsão para o próximo dia útil...")
    
    try:
        # Fazendo a requisição GET
        response = requests.get(URL)
        
        # Verifica se a requisição foi bem sucedida
        if response.status_code == 200:
            data = response.json()
            
            print("\n" + "="*40)
            print(f"📈 RESULTADO PARA {data['ticker']}")
            print("="*40)
            print(f"💰 Preço Previsto: {data['currency']} {data['prediction_next_day']:.2f}")
            print(f"📊 Dados Analisados: {data['info']['data_points_used']} pregões")
            print(f"🧠 Tensor Shape: {data['info']['input_shape']}")
            print("="*40)
            print("✅ Consulta realizada com sucesso!")
            
        else:
            print(f"❌ Erro na API: Status {response.status_code}")
            print(f"Detalhes: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Erro: A API não parece estar rodando. Certifique-se de que o Uvicorn está ativo.")
    except Exception as e:
        print(f"❌ Ocorreu um erro inesperado: {e}")

if __name__ == "__main__":
    consultar_previsao()