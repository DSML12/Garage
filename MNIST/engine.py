from model import ResNet34
from dataset import CustomDatasetTrain
import pandas as pd
import torch 
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score

device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(device)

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
        model = model.to(device)

        #for multi-gpu
        #model = nn.DataParallel(model)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(5):
            print(f'fold: {fold} and epoch: {epoch}')
            model.train()
            loss_score = []
            accu_score = []
            for data in tqdm(train_dataloader, total = len(train_dataloader)):
                optimizer.zero_grad()
                image = data['image'].to(device, dtype=torch.float)
                target = data['target'].to(device, dtype=torch.long)

                _, pred = model(image)
                pred_label = np.argmax(pred.cpu().detach().numpy() , axis=1)
                accuracy = accuracy_score(pred_label, data['target'])
                
                print(f'Accuracy score: {accuracy}')
                loss = loss_fn(pred, target)
                print(f'J {loss.cpu().detach().numpy()}')
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                for data in valid_dataloader:
                    image = data['image'].to(device, dtype=torch.float)
                    target = data['target'].to(device, dtype=torch.long)
                    
                    _, pred = model(data['image'])
                    pred_label = np.argmax(pred.cpu().detach().numpy() , axis=1)
                    accuracy = accuracy_score(pred_label, data['target'])
                    accu_score.append(accuracy)
                    
                    print(f'Accuracy score: {accuracy}')
                    loss = loss_fn(pred, target)
                    loss_score.append(loss.cpu().detach().numpy())
            print(np.mean(loss_score))
            print(np.mean(np.array(accu_score)))
