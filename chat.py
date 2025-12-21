import torch
import torch.nn.functional as F
from tokenizer import encode, decode, vocab_size
from model import MiniLLM

model = MiniLLM(vocab_size, 64)
model.load_state_dict(torch.load("model.pth"))
model.eval()

print("Mini LLM Chat (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    prompt = f"User: {user_input}\nBot: "
    tokens = torch.tensor(encode(prompt)).unsqueeze(0)

    for _ in range(80):
        logits = model(tokens[:, -50:])
        probs = F.softmax(logits / 0.6, dim=-1)
        next_token = torch.multinomial(probs, 1)
        tokens = torch.cat([tokens, next_token], dim=1)

    output = decode(tokens[0].tolist())
    reply = output[len(prompt):].split("\n")[0]

    print("Bot:", reply, "\n")
