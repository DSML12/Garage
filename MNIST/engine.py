from model import ResNet34
from dataset import CustomDatasetTrain
import pandas as pd
import torch 
import torch.nn as nn
from tqdm import tqdm

train = pd.read_csv('train_folds.csv')

def run():
    loss_fn = nn.CrossEntropyLoss()
  
    for fold in range(5):
        train_folds = [i for i in range(5)]
        train_folds.remove(fold)
        valid_folds = [fold]
    
        train_dataset = CustomDatasetTrain(folds = train_folds, data=train, image_height = 28, image_width = 28, std = [0.229, 0.224, 0.225] , mean =  [0.485, 0.456, 0.406])
        valid_dataset = CustomDatasetTrain(folds = valid_folds, data=train, image_height = 28, image_width = 28, std = [0.229, 0.224, 0.225] , mean =  [0.485, 0.456, 0.406])
    
        train_dataloader = torch.utils.data.DataLoader(train_dataset, shuffle=True, batch_size=512)
        valid_dataloader = torch.utils.data.DataLoader(valid_dataset, shuffle=True, batch_size=512)
        
        model = ResNet34()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(5):
            print(epoch)
            model.train()
            score = []
            for data in tqdm(train_dataloader, total = len(train_dataloader)):
                optimizer.zero_grad()
                _, pred = model(data['image'])
                loss = loss_fn(pred, data['target'])
                #print(f'J {loss.detach().numpy()}')
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                for data in valid_dataloader:
                    _, pred = model(data['image'])
                    loss = loss_fn(pred, data['target'])
                    score.append(loss.detach().numpy())
            print(np.mean(score))
