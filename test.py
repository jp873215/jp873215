import torch
import torch.nn as nn
import numpy

vocab_size = 10
emb_size = 4
B, T = 2, 3

embedding = nn.Embedding(vocab_size, emb_size)

x = torch.tensor([
    [1, 2, 3],   # sentence 1
    [4, 5, 6]    # sentence 2
])  # shape (2, 3)

emb = embedding(x)
print(emb)
print("embedding.weight shape:", embedding.weight)
print("emb shape:", emb.shape)
