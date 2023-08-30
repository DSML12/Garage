import torch
from torchvision import transforms as T
import torch.nn as nn
import pandas as pd
import numpy as np
from PIL import Image
import joblib

class CustomDatasetTrain():
    def __init__(self, folds, data, image_height, image_width, std, mean, augmentation=None, targets=None):
        #self.data = data.drop(['image_id','label', 'kfold'], axis=1).values
        data = data.loc[data.kfold.isin(folds)].reset_index()
        self.targets = data['label'].values
        self.image_ids = data['image_id'].values
        if len(folds) == 1:
            self.augmentation = T.Compose([
                T.Resize(size=(image_height, image_width)),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std)
            ])
        else:
            self.augmentation = T.Compose([
                T.Resize(size=(image_height, image_width)),
                #T.RandomAffine(degrees = 5, scale = (0.01, 0.01), translate = (0.001,0.001), shear = None),
                #T.RandomHorizontalFlip(p=.6),
                #T.RandomVerticalFlip(p=.6),
                T.ToTensor(),
                T.Normalize(mean= mean, std = std)
            ])
    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image = joblib.load(f"images/{image_id}.pkl")
        image = image.reshape((28,28)).astype(float)

        #convert to RGB
        image = Image.fromarray(image).convert('RGB')

        #apply augmentation
        image = self.augmentation(image)

        #channel first if it is not
        #image = image.permute((2, 0, 1))

        return {
            'image_id': image_id,
            'image': image,
            'target': torch.tensor(self.targets[index], dtype=torch.long)
        }
        
