import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_size=5, hidden_size=32, num_layers=2):
        """
        input_size=5 porque usamos: Close, Volume, RSI_14, EMA_20, EMA_50
        """
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # A camada LSTM que processa a sequência
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # Camada de saída para prever 1 único valor (o próximo Close)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # Inicialização do estado oculto e da célula (h0, c0)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Forward pass pela LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Pegamos apenas a saída do último passo de tempo da sequência
        out = self.linear(out[:, -1, :])
        return out