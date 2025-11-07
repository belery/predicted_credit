import pandas as pd
import torch
from torch.utils.data import Dataset
from data_process import dataset_loader

class CreditDataset(Dataset):
    def __init__(self, path, if_train=True):
        self.data, self.labels = dataset_loader(path, if_train)
        self.if_train = if_train
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        fratures = row[:-1].values.astype('float32')
        labels = float(row.iloc[-1])
        labels = 1.0 if labels >= 1.0 else 0.0 
        return torch.tensor(fratures), torch.tensor(labels)
    
if __name__ == '__main__':
    dataset = CreditDataset('playground-series-s5e11/train.csv')
    print(len(dataset))
    data, labels = dataset[0]
    a = {True: 0, False: 0}
    for i in range(len(dataset)):
        data, labels = dataset[i]
        if labels == 1.0:
            a[True] += 1
        else:
            a[False] += 1
    print(a)