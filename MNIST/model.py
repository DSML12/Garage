import torch 
import torch.nn as nn
import pretrainedmodels
import numpy as np

class ResNet34(nn.Module):
    def __init__(self):
        super(ResNet34, self).__init__()
        self.base = pretrained.__dict__['reset34'](pretrained = 'imagenet')
        self.pool = nn.AvgPool2d((3,3), stride=(2,2))
        self.l1 = nn.Linear(512, 200)
        self.relu = nn.ReLU()
        self.out = nn.Linear(200, 10)
        
        #multi-label classification
        #self.out1 = nn.Linear(200, 10)
        #self.out2 = nn.Linear(200, 168)

    def forward(x):
        x = self.base.features(x)
        embed = self.pool(x)
        x = self.l1(embed)
        x = self.relu(x)
        x = self.out(x)
        return embed, x
        
        #multi-label classification
        #o1 = self.out1(x)
        #o2 = self.out2(x)
        #return embed, o1, o2
