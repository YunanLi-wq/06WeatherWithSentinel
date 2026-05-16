import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from models import TransformerRegressor, LSTMRegressor
from sklearn.metrics import r2_score




class CustomDataset(Dataset):
    def __init__(self, dataframe, feature_columns, label_column):
        """
        Args:
            dataframe (pd.DataFrame): The DataFrame containing the data.
            feature_columns (list): A list of column names to be used as features.
            label_column (str): The column name to be used as the label.
        """
        self.features = dataframe[feature_columns].values
        self.labels = dataframe[label_column].values

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # Convert to tensors
        features = torch.tensor(self.features[index], dtype=torch.float).unsqueeze(0)
        label = torch.tensor(self.labels[index], dtype=torch.float)
        return features, label
# Define your data

summary = pd.read_csv('../04NDVI_PredictYield/1stTest/SentinelWeatherMerge.csv',index_col=0)
corrtable = pd.read_csv('../04NDVI_PredictYield/1stTest/CorrelationTable.csv',index_col=0)
corrtable2 = pd.read_csv('../04NDVI_PredictYield/1stTest/weatherCorrelation.csv',index_col=0)

for sentinelThreshold in range(1,0 , -1):
    HighReColumns = corrtable[corrtable['Yield'].abs()>=(sentinelThreshold/10)]['index'].tolist()
    for weatherThreshold in range(1, 0 ,-1):
        HighReColumns2 = corrtable2[corrtable2['Yield'].abs()>=(weatherThreshold/10)]['index'].tolist()

        # HighReColumns = HighReColumns+HighReColumns2

        df = summary[HighReColumns+HighReColumns2+['Yield']]
        # print(HighReColumns)
        df = df.dropna().reset_index(drop = True)
features = HighReColumns+HighReColumns2
train, test = train_test_split(df, test_size=0.2, random_state=92)
Xtrain = train[features]
Xtest = test[features]
Ytrain = train['Yield']
Ytest = test['Yield']
# Create dataset and dataloader
# print(HighReColumns)
feature_columns = HighReColumns[0:10]
label_column = 'Yield'
# print(Ytrain)
dataset = CustomDataset(train, feature_columns, label_column)
train_loader = DataLoader(dataset, batch_size=10, shuffle=True)

test_dataset = CustomDataset(test, feature_columns, label_column)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)


# Training the model
def train_model(model, dataloader, optimizer, criterion, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for features, labels in dataloader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / len(dataloader)}")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Suppose each sample has 10 features
model = TransformerRegressor(input_dim=10, num_layers=3, nhead=4, dim_feedforward=256)


# model = LSTMRegressor(input_size=1, hidden_size=50, num_layers=1, output_size=1).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
train_model(model, train_loader, optimizer, criterion, num_epochs=10)

# Assuming X_test and Y_test are your test sequences and labels

def evaluate(model, dataloader):
    model.eval()
    total_loss = 0
    predictions = []
    actuals = []

    with torch.no_grad():
        for features, labels in dataloader:
            features, labels = features.to(device), labels.to(device)

            outputs = model(features)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predictions.extend(outputs.view(-1).cpu().numpy())
            actuals.extend(labels.view(-1).cpu().numpy())

    average_loss = total_loss / len(dataloader)
    print(f'Test Loss: {average_loss}')
    return predictions, actuals

predictions, actuals = evaluate(model, test_loader)

from sklearn.metrics import mean_squared_error, mean_absolute_error

mse = mean_squared_error(actuals, predictions)
mae = mean_absolute_error(actuals, predictions)
rmse = np.sqrt(mse)

print(f"Mean Squared Error: {mse}")
print(f"Mean Absolute Error: {mae}")
print(f"Root Mean Squared Error: {rmse}")

r2 = r2_score(actuals, predictions)
print("R^2 Score:", r2)
# import matplotlib.pyplot as plt
#
# # Plot actual vs predicted values
# plt.figure(figsize=(10, 5))
# plt.plot(actuals, label='Actual', color='blue', marker='o')
# plt.plot(predictions, label='Predicted', color='red', marker='x')
# plt.title('Actual vs Predicted')
# plt.xlabel('Sample Index')
# plt.ylabel('Values')
# plt.legend()
# plt.grid(True)
# plt.show()
