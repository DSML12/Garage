from dataset import CustomDatasetTrain
from model import BertBaseUncased
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from transformers import BertTokenizer
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch

data = pd.read_csv("IMDB_Dataset/IMDB_Dataset.csv")
data['sentiment'] = data['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)

#split data to train and test
train, test, y_train, y_test = train_test_split(data['review'], data['sentiment'], test_size = 0.2, stratify = data['sentiment'], shuffle=True)

#convert to df
train = pd.DataFrame(train).reset_index(drop=True)
test = pd.DataFrame(test).reset_index(drop=True)

#add kfold column 
#add label back to train
train['kfold'] = -1
train['sentiment'] = list(y_train.values)

#train.reset_index()
skf = StratifiedKFold(n_splits=5, shuffle=True)

for fold, (train_idx, valid_idx) in enumerate(skf.split(train, y_train.values)):
    train.loc[valid_idx, 'kfold'] = fold
    
#train.head()

def run():
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    loss_fn = nn.BCEWithLogitsLoss()
    for fold in range(5):
        train_folds = [i for i in range(5)]
        train_folds.remove(fold)
        valid_folds = [fold]
    
        train_dataset = CustomDatasetTrain(folds = train_folds, data=train, tokenizer = tokenizer, max_len = 512)
        valid_dataset = CustomDatasetTrain(folds = valid_folds, data=train, tokenizer = tokenizer, max_len = 512)
    
        train_dataloader = torch.utils.data.DataLoader(train_dataset, shuffle=True, batch_size=5)
        valid_dataloader = torch.utils.data.DataLoader(valid_dataset, shuffle=True, batch_size = 5)
    
        model = BertBaseUncased()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for epoch in range(5):
            print(epoch)
            model.train()
            score = []
            for data in tqdm(train_dataloader, total = len(train_dataloader)):
                optimizer.zero_grad()
                pred = model(data['input_ids'], data['attention_mask'], data['token_type_ids'])
                loss = loss_fn(pred, data['target'].unsqueeze(1))
                print(f'J {loss.detach().numpy()}')
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                for data in valid_dataloader:
                    pred = model(data['input_ids'], data['attention_mask'], data['token_type_ids'])
                    loss = loss_fn(pred, data['target'].unsqueeze(1))
                    score.append(loss.detach().numpy())
            print(np.mean(score))

