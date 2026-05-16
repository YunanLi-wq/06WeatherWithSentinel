import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import torch.nn.functional as F
# Assuming your data is in a DataFrame `df`
# Encode your categorical stage data
PreDir = './PredictionDataset/'
mergeDaily = 'MergeDaily/'
resultdir = './ModelResult/'

# dfresult = pd.read_csv(PreDir+'SentinelStage.csv',index_col=0)
# df = dfresult.drop(['DaysAfterSowing'],axis=1)

df = pd.read_csv(PreDir+'BalancedSentinelStage.csv',index_col=0)

df = df.dropna().reset_index(drop=True)

# Encode the 'stage' column to have labels from 0 to number_of_classes-1
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(df['Stage'])


# Convert features and labels to tensors
features = torch.tensor(df.drop(['Stage'],axis=1).values).float()
targets = torch.tensor(encoded_labels).long()

# Create a dataset and dataloader
dataset = TensorDataset(features, targets)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

import torch
import torch.nn as nn
import torch.nn.functional as F

#
# class CNNModel(nn.Module):
#     def __init__(self, num_classes):
#         super(CNNModel, self).__init__()
#         self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)  # Preserves length
#         self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
#         self.pool = nn.MaxPool1d(2, 2)
#         # Calculate the output size dynamically or manually verify
#         self.output_size = 64 * 6  # Adjust this based on your specific architecture
#         self.fc1 = nn.Linear(self.output_size, 100)
#         self.fc2 = nn.Linear(100, num_classes)
#
#     def forward(self, x):
#         x = x.view(x.size(0), 1, -1)  # Ensure input is [batch_size, channels, length]
#         x = self.conv1(x)
#         x = F.relu(x)
#         x = self.pool(x)
#         x = self.conv2(x)
#         x = F.relu(x)
#         x = self.pool(x)
#         x = torch.flatten(x, 1)
#         x = self.fc1(x)
#         x = F.relu(x)
#         x = self.fc2(x)
#
#         return x



class CNNModel(nn.Module):
    def __init__(self, num_classes):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)  # Preserves length
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2, 2)
        # Calculate the output size dynamically or manually verify
        self.output_size = 64 * 6  # Adjust this based on your specific architecture
        self.fc1 = nn.Linear(self.output_size, 100)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), 1, -1)  # Ensure input is [batch_size, channels, length]
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


class EnhancedCNNModel(nn.Module):
    def __init__(self, num_classes, input_length=24):
        super(EnhancedCNNModel, self).__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(256)
        self.pool = nn.MaxPool1d(2, 2)
        self.dropout = nn.Dropout(0.5)
        final_length = input_length // (2 ** 3)  # Assuming 3 pooling layers
        self.fc1 = nn.Linear(256 * final_length, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), 1, -1)  # Reshape to (batch_size, channels, sequence_length)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

num_features = 16
num_classes = 6
# Instantiate the model, loss function, and optimizer
model = CNNModel(num_classes)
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
accdf.to_csv(resultdir+'EnhancedCNNModel.csv')
# To evaluate the model, you can run the model on a validation set and calculate accuracy or other metrics.


predictions = np.array(predictions)
true_labels = np.array(true_labels)

accuracy = accuracy_score(true_labels, predictions)
print(f"Accuracy: {accuracy:.2f}")
report = classification_report(true_labels, predictions, target_names=label_encoder.classes_)  # adjust class names as needed
print(report)