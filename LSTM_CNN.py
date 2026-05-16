import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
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

X = df.drop(['Stage'],axis=1).values
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)
pca = PCA(n_components=0.95)
X_scaled = pca.fit_transform(X_scaled)

# Convert features and labels to tensors
features = torch.tensor(X_scaled).float()
targets = torch.tensor(encoded_labels).long()

# Create a dataset and dataloader
dataset = TensorDataset(features, targets)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)


class LSTM_CNN_Model(nn.Module):
    def __init__(self, num_features, hidden_dim, num_classes):
        super(LSTM_CNN_Model, self).__init__()
        self.lstm = nn.LSTM(input_size=num_features, hidden_size=hidden_dim, batch_first=True)
        self.conv = nn.Conv1d(in_channels=hidden_dim, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2, padding=1)  # Adjust these parameters if necessary
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # LSTM layer
        x, _ = self.lstm(x)
        x = x.permute(0, 2, 1)  # Rearrange dimensions for Conv1d

        # Convolution layer
        x = F.relu(self.conv(x))

        # Check input to the pooling layer
        # print("Input to pool shape:", x.shape)

        # Pooling layer
        x = self.pool(x)
        # print("Output from pool shape:", x.shape)

        # Continue with flattening and fully connected layer
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# input_dim = 16 # Number of features per time step
# hidden_dim = 64  # Number of features in hidden state
# num_layers = 2  # Number of stacked LSTM layers
# num_classes = 6
# num_features = input_dim
#
# model = LSTM_CNN_Model(input_dim, hidden_dim, num_classes)
num_features = 16  # Number of features per timestep
hidden_dim = 50   # Number of hidden units in the LSTM
num_classes = 6  # Number of classes for classification

model = LSTM_CNN_Model(num_features, hidden_dim, num_classes)
# model.initialize_seq_length(100)  # A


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
accdf.to_csv(resultdir+'LSTM_CNN.csv')
# To evaluate the model, you can run the model on a validation set and calculate accuracy or other metrics.


predictions = np.array(predictions)
true_labels = np.array(true_labels)

accuracy = accuracy_score(true_labels, predictions)
print(f"Accuracy: {accuracy:.2f}")
report = classification_report(true_labels, predictions, target_names=label_encoder.classes_)  # adjust class names as needed
print(report)