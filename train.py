
import torch
import torch.nn as nn
from tokenizer import encode, vocab_size
from model import MiniLLM

text = open("data.txt").read()
data = torch.tensor(encode(text), dtype=torch.long)

model = MiniLLM(vocab_size, 64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for step in range(8000):
    i = torch.randint(0, len(data) - 10, (1,)).item()

    x = data[i:i+9].unsqueeze(0)
    y = data[i+9]

    logits = model(x)
    loss = loss_fn(logits, y.unsqueeze(0))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 300 == 0:
        print(f"step {step} | loss {loss.item():.4f}")

torch.save(model.state_dict(), "model.pth")
print("Training complete")


