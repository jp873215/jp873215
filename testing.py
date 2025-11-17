import torch

V = 5   # vocab size (5 tokens)
B = 1   # batch size (1 sequence)
T = 3   # seed sequence length

itos = ["<pad>", "H", "E", "L", "O"]
stoi = {c: i for i, c in enumerate(itos)}

seed_text = "HEL"
input_ids = [[1, 2, 3]]  # indices for H, E, L  -> shape (1,3)

def model(x, hidden=None):
    # pretend the logits are just random scores
    B, T = x.shape
    V = 5
    logits = torch.randn(B, T, V)  # (B, T, V)
    hidden = None
    return logits, hidden

logits, hidden = model(input_ids)

out_chars = list(seed_text)      # ['H', 'E', 'L']
cur = input_ids[:, -1].unsqueeze(1)

logits, hidden = model(cur, hidden)  # (1,1,5)

logits = logits[:, -1, :] / 1.0

probs = torch.softmax(logits, dim=-1)

next_id = torch.multinomial(probs, num_samples=1)

ch = itos[int(next_id[0,0].item())]

print(ch)