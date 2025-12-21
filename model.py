import torch
import torch.nn as nn

class MiniLLM(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super().__init__()

        self.embed = nn.Embedding(vocab_size, embed_size)

        self.attn = nn.MultiheadAttention(
            embed_dim=embed_size,
            num_heads=4,
            batch_first=True
        )

        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x):
        x = self.embed(x)              
        x, _ = self.attn(x, x, x)      
        x = x[:, -1, :]                
        return self.fc(x)







