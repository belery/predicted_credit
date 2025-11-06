import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from dataset import CreditDataset
from model import LoanClassifier
data = CreditDataset(path='playground-series-s5e11/train.csv')
model = LoanClassifier(17)
criterion = nn.BCEWithLogitsLoss()

model.train()
dataloader = DataLoader(data, batch_size=256, shuffle=True)

for epoch in range(10):
    for i, (x, y) in enumerate(dataloader):
        optimizer = Adam(model.parameters(), lr=0.00001)
        y_pred = model(x)
        y = y.view(-1, 1)
        loss = criterion(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % 100 == 0:
            print(f'Epoch: {epoch}, Loss: {loss.item()}')
    if epoch % 5 == 0:
        torch.save(model.state_dict(), f'model_epoch_{epoch}.pt')
