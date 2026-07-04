import torch
import torch.nn as nn
import torch.nn.functional as F

from model.block import TransformerBlock


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.token_emb = nn.Embedding(
            config.vocab_size,
            config.d_model
        )

        self.pos_emb = nn.Embedding(
            config.context_len,
            config.d_model
        )

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        self.ln_f = nn.LayerNorm(config.d_model)

        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )

        self.apply(self._init_weights)
        self.lm_head.weight = self.token_emb.weight  # weight tying, reduces parameters by d_model*vocab_size
         
    def _init_weights(self, module):   # GPT-2 style initialization — small std=0.02 prevents softmax saturation 
        if isinstance(module, nn.Linear): #default std=1/sqrt(fan_in){fan_in=d_model->std=0.051}
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding): #default std=1
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, targets=None):

        B, T = x.shape
        tok_emb = self.token_emb(x)  #creating token embeddings   #(B,T)->(B,T,384)
        pos = torch.arange(T, device=x.device)   #creating positions
        pos_emb = self.pos_emb(pos)   #creating position embeddings   #shape=(T,384) every sequence in the batch uses the same positions.

        x = tok_emb + pos_emb   #(64,256,384)+(256,384)->(64,256,384)
        x = self.dropout(x)

        for block in self.blocks:    #shape doesn't change only the values becomes more contextual
            x = block(x)

        x = self.ln_f(x)  #final layer normalisation
        logits = self.lm_head(x)  #unnormalised outputs

        loss = None

        if targets is not None:    #for training
            logits = logits.view(B * T, -1)  #flatten for cross entropy  #(64,256,65)->(16384, 65)
            targets = targets.view(B * T)    #target shape originally is (64,256)->(16384)
            loss = F.cross_entropy(logits, targets) #probabilities = softmax(logits)->correct_probability = probabilities[target]->loss = -log(correct_probability)

        return logits, loss
    
        
    