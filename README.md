Stock Predictor Pro - Tech Challenge (Fase 4)

Este projeto é uma solução completa de MLOps para a predição de preços de fechamento de ações da B3 (ex: PETR4.SA). A solução utiliza redes neurais recorrentes (LSTM), otimização de hiperparâmetros com Ray Tune, rastreamento de experimentos com MLflow e entrega via FastAPI em um ambiente containerizado com Docker.

1 - Arquitetura e Tecnologias
O projeto foi construído seguindo os princípios de modularização e automação:
    Deep Learning: PyTorch & PyTorch Lightning (Modelo LSTM).
    Otimização: Ray Tune (Busca exaustiva da melhor arquitetura de neurônios e camadas).
    Rastreamento: MLflow (Logs de métricas, parâmetros e visualização de experimentos).
    API: FastAPI com suporte a CORS e documentação automática (Swagger).
    Infraestrutura: Docker & Docker Compose para portabilidade total.
    Gerenciamento de Pacotes: Poetry.

2 - Funcionamento do Projeto
O fluxo de trabalho é dividido em duas etapas principais:
1.0 Ciclo de Treino e Tuning:
  Ao executar o módulo de treino, o sistema:
    Coleta dados históricos via YFinance.
    Inicia uma busca do Ray Tune para encontrar a melhor combinação de hidden_size, num_layers e lr.
    Registra cada tentativa no MLflow (visualizável em localhost:5000).
    Auto-Retreino: Após encontrar a melhor config, o script realiza um treino final, salva o arquivo best_config.json e exporta os pesos do modelo (.pth) e o scaler (.pkl) para a pasta de artefatos da API.

1.1 Ciclo de Inferência (API):
    A API carrega dinamicamente a arquitetura definida no treino. Ela oferece endpoints para saúde do sistema e predição em tempo real. 

3 - Como Rodar com Docker
Certifique-se de ter o Docker Desktop instalado e rodando.
1.1 - Preparar os Artefatos:
    O Docker precisa que o modelo já tenha sido treinado pelo menos uma vez localmente para copiar os pesos.
    # Certifique-se de estar na raiz do projeto
    poetry run python -m app.train.train

1.2 - Build e Inicialização:
  Execute o comando abaixo para construir a imagem e subir o container:
    docker-compose up --build
  A API estará disponível em: http://localhost:8000

4 - Endpoints da API
 Rota	          Método	Descrição
/docs	            GET	Documentação Interativa (Swagger UI)
/health	            GET	Verifica se o modelo e o scaler foram carregados corretamente
/predict	        GET	Predição para o ativo padrão (PETR4.SA)
/predict/{ticker}	GET	Predição para qualquer ativo (ex: /predict/VALE3.SA)

5 - Visualizando Experimentos (MLflow)
Para visualizar os logs das rodadas de treino e gráficos de perda, rode o comando:
    poetry run mlflow ui
Acesse http://localhost:5000 no seu navegador.

6 - Estrutura de Pastas
TECH-CHALLENGE-FASE-4/
├── src/
│   ├── app/
│   │   ├── api/          # Código da API FastAPI (main.py)
│   │   ├── inference/    # Artefatos do modelo (.pth, .pkl)
│   │   └── train/        # Scripts de treino, tuning e pipeline
│   ├── pyproject.toml    # Dependências Poetry
│   └── best_config.json  # Configuração otimizada gerada pelo Ray Tune
├── Dockerfile            # Configuração da imagem Docker
├── docker-compose.yml    # Orquestração do container
└── README.md             # Documentação do projeto

7 - Dica de Avaliação
    Os pesos do modelo e as configurações de arquitetura são gerados dinamicamente. Isso garante que a API sempre utilize a versão mais performática encontrada durante a fase de experimentação, sem necessidade de alteração manual no código de produção.

8 - Próximos Passos & Melhorias Futuras
  O projeto foi desenhado para ser escalável. Abaixo, as frentes de evolução planejadas:
8.1 Treinamento Multi-Ativo (Global Model)
    Expansão do Dataset: Atualmente o tuning é focado em PETR4.SA. Uma evolução natural é treinar o modelo em um pool de ativos (ex: todas as ações do IBOV) para que a LSTM aprenda padrões sistêmicos do mercado brasileiro, e não apenas de um ticker específico.

    Model Factory: Implementar um pipeline que, dado uma lista de tickers, realize o tuning e o deploy de artefatos individualizados por setor.

8.2 Engenharia de Features Avançada:
    Indicadores Técnicos: Incorporar métricas como RSI (IFR), Médias Móveis (SMA/EMA) e Bandas de Bollinger como variáveis de entrada (input_size > 5).

    Análise de Sentimento: Integrar processamento de linguagem natural (NLP) para capturar o sentimento de notícias e redes sociais (Twitter/X) sobre os ativos, correlacionando-os com a volatilidade.

8.3 Maturidade MLOps:
    Model Registry: Utilizar o Model Registry do MLflow para gerenciar versões do modelo (Staging vs. Production).

    CI/CD Pipeline: Automatizar o build da imagem Docker e o retreino do modelo sempre que houver uma mudança significativa na acurácia (Drift Detection).

    Monitoramento de Drift: Implementar verificações automáticas para detectar quando o comportamento do mercado mudou tanto que o modelo atual tornou-se obsoleto (Data/Model Drift).

8.4 Interface de Usuário (Frontend)

    Desenvolvimento de um dashboard em Streamlit ou React para visualização gráfica das predições vs. valores reais, permitindo que usuários não técnicos interajam com a API.  