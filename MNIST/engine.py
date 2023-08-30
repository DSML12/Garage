from model import ResNet34
from dataset import CustomDatasetTrain
import pandas as pd
import torch 
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score

train = pd.read_csv('train_folds.csv')

def run():
    loss_fn = nn.CrossEntropyLoss()
  
    for fold in range(5):
        train_folds = [i for i in range(5)]
        train_folds.remove(fold)
        valid_folds = [fold]
    
        train_dataset = CustomDatasetTrain(folds = train_folds, data=train, image_height = 28, image_width = 28, std = [0.229, 0.224, 0.225] , mean =  [0.485, 0.456, 0.406])
        valid_dataset = CustomDatasetTrain(folds = valid_folds, data=train, image_height = 28, image_width = 28, std = [0.229, 0.224, 0.225] , mean =  [0.485, 0.456, 0.406])
    
        train_dataloader = torch.utils.data.DataLoader(train_dataset, shuffle=True, batch_size=10024)
        valid_dataloader = torch.utils.data.DataLoader(valid_dataset, shuffle=True, batch_size=10024)
        
        model = ResNet34()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(5):
            print(f'fold: {fold} and epoch: {epoch}')
            model.train()
            loss_score = []
            accu_score = []
            for data in tqdm(train_dataloader, total = len(train_dataloader)):
                optimizer.zero_grad()
                _, pred = model(data['image'])
                pred_label = np.argmax(pred.detach().numpy() , axis=1)
                accuracy = accuracy_score(pred_label, data['target'])
                
                print(f'Accuracy score: {accuracy}')
                loss = loss_fn(pred, data['target'])
                print(f'J {loss.detach().numpy()}')
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                for data in valid_dataloader:
                    _, pred = model(data['image'])
                    pred_label = np.argmax(pred.detach().numpy() , axis=1)
                    accuracy = accuracy_score(pred_label, data['target'])
                    accu_score.append(accuracy)
                    print(f'Accuracy score: {accuracy}')
                    loss = loss_fn(pred, data['target'])
                    loss_score.append(loss.detach().numpy())
            print(np.mean(loss_score))
            print(np.mean(np.array(accu_score)))
