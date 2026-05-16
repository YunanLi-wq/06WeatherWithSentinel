import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
# Assuming your data is in a DataFrame `df`
# Encode your categorical stage data
PreDir = './PredictionDataset/'
mergeDaily = 'MergeDaily/'
resultdir = './ModelResult/'
dfresult = pd.read_csv(PreDir+'SentinelStage.csv',index_col=0)
df = dfresult.drop(['DaysAfterSowing'],axis=1)
df = df.dropna().reset_index(drop=True)

# Encode the 'stage' column to have labels from 0 to number_of_classes-1
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(df['Stage'])


# Convert features and labels to tensors
features = torch.tensor(df.drop(['Stage'],axis=1).values).float()
targets = torch.tensor(encoded_labels).long()

# Create a dataset and dataloader
dataset = TensorDataset(features, targets)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Define the LSTM model
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))  # out: tensor of shape (batch_size, seq_length, hidden_dim)

        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out


class EnhancedLSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes, bidirectional=False, dropout_rate=0.5):
        super(EnhancedLSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # LSTM Layer
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                            bidirectional=bidirectional, dropout=dropout_rate if num_layers > 1 else 0)

        # Dropout layer
        self.dropout = nn.Dropout(dropout_rate)

        # Fully connected layer
        direction_factor = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_dim * direction_factor, num_classes)

    def forward(self, x):
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers * (2 if self.bidirectional else 1), x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers * (2 if self.bidirectional else 1), x.size(0), self.hidden_dim).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Pass the output of the last time step through dropout and the fully connected layer
        out = self.dropout(out[:, -1, :])  # Take the last time step output
        out = self.fc(out)
        return out

class SimplifiedLSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes, dropout_rate=0.3):
        super(SimplifiedLSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout_rate if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]  # Get the output of the last time step
        out = self.fc(out)
        return out


# Instantiate the model, loss function, and optimizer
model = LSTMModel(input_dim=24, hidden_dim=100, num_layers=2, num_classes=6)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 50
epochlist = []
acclist = []
losslist = []
predictions = []
true_labels = []
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    correct_predictions = 0
    total_predictions = 0
    for inputs, labels in dataloader:
        inputs = inputs.unsqueeze(1)  # Add a sequence dimension (batch, sequence, features)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

        predictions.extend(predicted.view(-1).cpu().numpy())  # Store predictions
        true_labels.extend(labels.view(-1).cpu().numpy())

    average_loss = total_loss / len(dataloader)
    accuracy = correct_predictions / total_predictions * 100

    epochlist.append(epoch)
    acclist.append(accuracy)
    losslist.append(average_loss)
    print(f'Epoch {epoch + 1}, Loss: {average_loss:.4f}, Accuracy: {accuracy:.2f}%')

accdf = pd.DataFrame({'epoch': epochlist, 'Accuracy': acclist,'Loss':losslist})
accdf.to_csv(resultdir+'LSTM5.csv')
# To evaluate the model, you can run the model on a validation set and calculate accuracy or other metrics.


predictions = np.array(predictions)
true_labels = np.array(true_labels)

accuracy = accuracy_score(true_labels, predictions)
print(f"Accuracy: {accuracy:.2f}")
report = classification_report(true_labels, predictions, target_names=label_encoder.classes_)  # adjust class names as needed
print(report)