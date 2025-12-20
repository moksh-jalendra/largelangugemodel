with open("data.txt","r",encoding="utf-8") as f :
    text = f.read()
    
    chars=sorted(list(set(text)))
    vocab_size = len(chars)

    stoi ={ch: i for i , ch in enumerate(chars)}

    itos = {i: ch for i , ch in enumerate(chars)}
    print(itos)

def encode(s):
    return [stoi[c] for c in s ]

def decode(l):
    return ''.join([itos[i] for i in l])




print(encode('hello'))
print (decode([23, 20, 27, 27, 30]))