import torch
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import CreditDataset
from model import LoanClassifier

data = CreditDataset(path='playground-series-s5e11/train.csv', if_train=True)
model = LoanClassifier(17)
class_weights = torch.tensor([185.0, 1.0])
criterion = nn.CrossEntropyLoss(weight=class_weights)


def focal_loss(inputs, targets, alpha=0.25, gamma=2):
    BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    pt = torch.exp(-BCE_loss)
    focal_factor = (1 - pt) ** gamma
    weights = torch.where(targets == 1, alpha, 1-alpha)
    loss = weights * focal_factor * BCE_loss
    return loss.mean()

model.train()
dataloader = DataLoader(data, batch_size=512, shuffle=True)
optimizer = Adam(model.parameters(), lr=0.00001)
for epoch in range(11):
    for i, (x, y) in enumerate(dataloader):
        y = y.float().unsqueeze(1)
        logits = model(x)
        loss = focal_loss(logits, y, alpha=0.25, gamma=2.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % 100 == 0:
            print(f'Epoch: {epoch}, Loss: {loss.item()}')
    if epoch % 5 == 0:
        torch.save(model.state_dict(), f'model_epoch_{epoch}.pt')
