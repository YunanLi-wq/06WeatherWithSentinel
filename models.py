import torch

from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np


class TransformerRegressor(nn.Module):
    def __init__(self, input_dim, num_layers, nhead, dim_feedforward, dropout=0.3):
        super(TransformerRegressor, self).__init__()
        self.linear_in = nn.Linear(input_dim, dim_feedforward)  # Ensure input_dim is set correctly
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_feedforward, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_linear = nn.Linear(dim_feedforward, 1)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = self.linear_in(x)
        x = self.dropout(x)
        x = self.transformer_encoder(x)
        x = self.output_linear(x[:, -1, :])
        return x


class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMRegressor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.regressor = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_time_step = lstm_out[:, -1, :]
        output = self.regressor(last_time_step)
        return output.squeeze(-1)  # Squeeze the last dimension