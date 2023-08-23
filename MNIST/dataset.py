import albumentations as a
import pickle
from PIL import Image
import numpy as np
import torch

class CustomDatasetTrain():
    
    def __init__(self, folds, data, image_height, image_width, mean, std, targets = None, image_ids=None, augmentations=None):
        #self.data = data.drop(['image_id','label', 'kfold'], axis=1).values
        data = data.loc[data.kfold.isin(folds)].reset_index()
        self.targets = data['label'].values
        self.image_ids = data['image_id'].values

        if len(folds) == 1:
            self.augmentations = a.Compose([a.Resize(height = image_height, width = image_width, always_apply = True), 
                                    a.Normalize(mean, std , always_apply = True)
                                ])
        else:
            self.augmentations = a.Compose([a.Resize(height = image_height, width = image_width, always_apply = True), 
                                    a.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=5, p=.9),
                                    a.Normalize(mean, std, always_apply = True)
                                ])
    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = joblib.load(f'images\{self.image_ids[index]}.pkl')
        image = image.reshape(28,28).astype(float)
        #convert to RGB
        image = Image.fromarray(image).convert("RGB")
        image = self.augmentations(image=np.array(image))['image']
        # Make channel first
        image = np.transpose(image, (2,0,1)).astype(np.float32)
        
        return {'image': torch.tensor(image, dtype=torch.float), 'label': torch.tensor(self.targets[index], dtype=torch.long)}

