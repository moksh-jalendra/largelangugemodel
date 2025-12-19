with open("data.txt","r",encoding="utf-8") as f :
    text = f.read()
    
    chars=sorted(list(set(text)))
    vocab_size = len(chars)

    itos = {i: ch for i , ch in enumerate(chars , start=5)}
    print(itos)