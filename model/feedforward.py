import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):   #x=output of attention layer
        x = self.fc1(x)
        x=self.gelu(x)
        x=self.dropout(x)
        x=self.fc2(x)
        
        return x
    



