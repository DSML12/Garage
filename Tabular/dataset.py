import numpy as np
import pandas as pd

class CustomDatasetTrain():

    def __init__(self, folds, data, target=None):
        #data in a dataframe
        data = data.loc[data.kfold.isin(folds)]
        self.id = data.id.values
        self.data = data.drop(['id', 'target'], axis=1).values
        self.target = data.target.values

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        return {'id': self.id[index], 
                'data': torch.tensor(self.data[index], dtype=torch.float), 
                'target':torch.tensor(self.target[index], dtype=torch.long)}


train_dataset = CustomDatasetTrain(folds = [0,1], data = x_train)
train_dataloder = torch.utils.data.DataLoader(train_dataset, batch_size = 5, shuffle=True)

        
