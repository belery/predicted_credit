import torch
import pandas as pd
import torch.nn as nn
from dataset import CreditDataset
from model import LoanClassifier
from torch.utils.data import DataLoader
eval_data = pd.read_csv('playground-series-s5e11/sample_submission.csv')
model = LoanClassifier(17)
model.load_state_dict(torch.load('model_epoch_0.pt'))
model.eval()
print(model)
data = CreditDataset(path='playground-series-s5e11/test.csv')
dataloader = DataLoader(data, batch_size=1, shuffle=False)
total_accrac = 0
for i, (x, _) in enumerate(dataloader):
    y_pred = model(x)
    if y_pred > 0.5:
        y_pred = 1
    else:
        y_pred = 0
    if eval_data.iloc[i]['loan_paid_back'] == y_pred:
        total_accrac += 1
    if i ==100:
        break

    
