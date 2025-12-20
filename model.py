import torch 
import torch.nn as nn 

class minigpt(nn.module) :
    def __init__(self , vocab_size,embed_size=64):
        super().__init__()

        self.embed = nn.embedding(vocab_size,embed_size)

        self.attn = nn.MultiheadAttention(embed_size , num_heads =2)

        self.fc = nn.Linear(embed_size , vocab_size)

    def forward(self , x) :
        x = self.embed(x)
        x = x.transpose(0, 1)
        attn_out, _ = self.attn(x, x, x)
        x = attn_out.transpose(0, 1)
        return self.fc(x)
    print('hi')






