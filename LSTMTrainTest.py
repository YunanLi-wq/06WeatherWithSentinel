import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
import numpy as np


PreDir = './PredictionDataset/'
resultdir = './ModelResult/'

dfresult = pd.read_csv(PreDir+'SentinelStage.csv',index_col=0)
df = dfresult.drop(['DaysAfterSowing'],axis=1)
df = df.dropna().reset_index(drop=True)

target = 'Stage'
X = df.drop(target, axis=1)  # Features
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

X_train_tensor = torch.tensor(X_train.values).float()
y_train_tensor = torch.tensor(y_train_encoded).long()  # use .long() for classification

X_test_tensor = torch.tensor(X_test.values).float()
y_test_tensor = torch.tensor(y_test_encoded).long()

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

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

input_size = X_train_tensor.shape[1]  # Number of features
hidden_layer_size = 50  # Can be tuned
output_size = len(label_encoder.classes_)  # Number of classes

model = LSTMModel(input_size, hidden_layer_size, output_size,num_classes=6)

criterion = nn.CrossEntropyLoss()  # Appropriate for classification with integer labels
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 50
epochlist = []
acclist = []
losslist = []
predictions = []
true_labels = []

for epoch in range(50):
    model.train()
    total_loss = 0
    for sequences, labels in train_loader:
        optimizer.zero_grad()
        # Ensure input is 3D
        outputs = model(sequences.unsqueeze(1))
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    print(f'Epoch {epoch + 1}, Average Loss: {average_loss:.4f}')

model.eval()
all_predictions = []
all_labels = []
with torch.no_grad():
    for sequences, labels in test_loader:
        outputs = model(sequences.unsqueeze(1))
        _, predicted = torch.max(outputs, 1)
        all_predictions.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

# Calculate accuracy and generate classification report
accuracy = accuracy_score(all_labels, all_predictions)
report = classification_report(all_labels, all_predictions, target_names=label_encoder.classes_)

print(f'Test Accuracy: {accuracy:.4f}')
print('Classification Report:\n', report)