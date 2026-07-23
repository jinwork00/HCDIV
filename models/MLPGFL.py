import torch
import torch.nn as nn
from torch.nn import functional as F
import loss.FocalLoss as FL

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.temporal = nn.Sequential(
            nn.Linear(configs.enc_in, configs.d_linear1),
            nn.Mish(),
            nn.Linear(configs.d_linear1, configs.d_linear2),
            nn.Mish(),
        )
        self.projection = nn.Linear(configs.d_linear2, configs.c_out)
        self.softmax = nn.Softmax(dim=-1)
        # self.dropout = nn.Dropout(configs.dropout)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight.data)

    def forward_loss(self, pred, true):
        generalized_focal_loss = FL.generalized_focal_loss(
            gamma=2,
            reduction='mean',
            device='cpu',
            dtype=torch.float32,
        )
        # print(pred.shape) # bathc, class
        # print(true.shape) # bathc, class

        return generalized_focal_loss(pred, torch.argmax(true.long(), axis=1))
        # return F.cross_entropy(pred, true)
    
    def forward(self, x, y):
        # x: [B, L, D]
        # x += self.temporal(x.transpose(1, 2)).transpose(1, 2)
        # pred = self.projection(x.transpose(1, 2)).transpose(1, 2)
        
        # indices = torch.nonzero(y == 1).squeeze()
        # y = indices[:,1].float()
                
        x = self.temporal(x)
        pred = self.projection(x)
        # pred = self.softmax(pred).squeeze()
        pred = pred.squeeze()

        return pred, self.forward_loss(pred, y)
    
    def predict(self, x):
        # x: [B, L, D]
        # x += self.temporal(x.transpose(1, 2)).transpose(1, 2)
        # pred = self.projection(x.transpose(1, 2)).transpose(1, 2)
        
        x = self.temporal(x)
        pred = self.projection(x)
        # pred = self.softmax(pred).squeeze()
        pred = pred.squeeze()

        # return pred
        return self.softmax(pred)