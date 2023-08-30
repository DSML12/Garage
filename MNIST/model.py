###############################################################################################################################
#                                    Analyze Pretraied Model Output                                                           #
###############################################################################################################################
import torch 
import torch.nn as nn
import pretrainedmodels
import numpy as np
from PIL import Image
import joblib
import torchvision.transforms as T
import numpy as np

image  = joblib.load('images/Train_0.pkl')
image = image.reshape(28,28).astype(float)
image = Image.fromarray(image).convert('RGB')

augmentation = T.Compose([
                T.Resize(size=(28, 28)),
                T.RandomAffine(degrees = 5, translate = (0.001,0.001), shear = None),
                T.RandomHorizontalFlip(p=.6),
                T.RandomVerticalFlip(p=.6),
                T.ToTensor(),
                T.Normalize(mean= [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])
            ])
image = augmentation(image)
image = image.unsqueeze(0)
image.shape

model_name = 'resnet34' # could be fbresnet152 or inceptionresnetv2
model = pretrainedmodels.__dict__[model_name](pretrained='imagenet')
model.eval()

x = model(image)
x.shape #returns torch.Size([1, 1000]) the prob of being in the 1000 classes

x = model.features(image) #returns the output from the layers before the last average pooling layer

################################################################################################################################
#                                           Fine-tunned Model                                                                  #
################################################################################################################################

import torch 
import torch.nn as nn
import pretrainedmodels
import numpy as np

class ResNet34(nn.Module):
    def __init__(self):
        super(ResNet34, self).__init__()
        self.base = pretrainedmodels.__dict__['resnet34'](pretrained = 'imagenet').eval()
        self.pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.l1 = nn.Linear(512, 200)
        self.relu = nn.ReLU()
        self.out = nn.Linear(200, 10)
        
        #multi-label classification
        #self.out1 = nn.Linear(200, 10)
        #self.out2 = nn.Linear(200, 168)

    def forward(self, x):
        batch_size = x.shape[0]
        x = self.base.features(x)
        #since l1 is a 512x200 weights matrix, embed should be a batch_size X 512 matrix
        embed = self.pool(x).reshape(batch_size, x.shape[1])
        x = self.l1(embed)
        x = self.relu(x)
        x = self.out(x)
        return embed, x
        
        #multi-label classification
        #o1 = self.out1(x)
        #o2 = self.out2(x)
        #return embed, o1, o2
