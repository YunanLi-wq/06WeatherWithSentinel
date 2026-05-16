import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
import pandas as pd
# Assume df is your DataFrame containing the data
PreDir = './PredictionDataset/'
mergeDaily = 'MergeDaily/'
dfresult = pd.read_csv(PreDir+'SentinelStage.csv',index_col=0)
df = dfresult.drop(['DaysAfterSowing'],axis=1)
df = df.dropna().reset_index(drop=True)

# Encode the 'stage' column to have labels from 0 to number_of_classes-1
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(df['Stage'])


# Convert features and labels to tensors
features = torch.tensor(df.drop(['Stage'],axis=1).values).float()
targets = torch.tensor(encoded_labels).long()

dataset = TensorDataset(features, targets)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Define the Transformer model
class TransformerModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(input_dim, 512)
        # Enable batch_first in the encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            dim_feedforward=2048,
            batch_first=True  # Set this to True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # Embed and process input where x has shape [batch_size, features]
        x = self.embedding(x)
        x = x.unsqueeze(1)  # Add sequence dimension
        # Process x where the primary dimension is now batch
        x = self.transformer(x)
        x = x.squeeze(1)
        x = self.fc(x)
        return x

# class TransformerModel(nn.Module):
#     def __init__(self, input_dim, num_classes):
#         super(TransformerModel, self).__init__()
#         self.embedding = nn.Linear(input_dim, 512)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
#         self.fc = nn.Linear(512, num_classes)  # num_classes should be 6
#
#     def forward(self, x):
#         x = self.embedding(x)
#         x = x.unsqueeze(1)  # Add sequence dimension
#         x = self.transformer(x)
#         x = x.squeeze(1)
#         x = self.fc(x)
#         return x

# Now the rest of your setup, training loop, etc., remains the same.
model = TransformerModel(input_dim=features.shape[1], num_classes=6)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 50  # Increase or adjust based on training performance
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for inputs, labels in dataloader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f'Epoch {epoch+1}, Average Loss: {total_loss / len(dataloader)}')
