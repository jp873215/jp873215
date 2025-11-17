# char_lm.py
import os
import math
import random
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

def build_vocab(text):
    chars = sorted(list(set(text)))
    stoi = {ch:i for i,ch in enumerate(chars)}
    itos = {i:ch for ch,i in stoi.items()}
    return stoi, itos

class CharDataset(Dataset):
    def __init__(self, text, seq_len):
        self.text = text
        self.seq_len = seq_len
        self.stoi, self.itos = build_vocab(text)
        self.vocab_size = len(self.stoi)
        # encode whole text as ints
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)

    def __len__(self):
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.seq_len]
        y = self.data[idx + 1: idx + 1 + self.seq_len]  # next char targets (same length)
        return x, y

class CharLSTM(nn.Module):
    def __init__(self, vocab_size, emb_size=128, hidden_size=512, num_layers=2, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)
        self.lstm = nn.LSTM(input_size=emb_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        # x: (B, T)
        emb = self.embedding(x)            # (B, T, E)
        out, hidden = self.lstm(emb, hidden)  # out: (B, T, H)
        logits = self.fc(out)             # (B, T, V)
        return logits, hidden

@torch.no_grad()
def sample(model, stoi, itos, device, seed_text="The", length=400, temperature=1.0):
    model.eval()
    inv = {v:k for k,v in stoi.items()}
    # encode seed
    input_ids = torch.tensor([[stoi.get(ch, 0) for ch in seed_text]], dtype=torch.long).to(device)
    '''
    input_ids = [[1,2,3]]
    '''
    hidden = None
    logits, hidden = model(input_ids, hidden)
    out_chars = list(seed_text)
    cur = input_ids[:, -1].unsqueeze(1)  # last char id shaped (B,1)
    '''
    unsqueeze basically adds a dim, whereas squeeze removes one
    cur = [[[1],
            [2],
            [3]]]
    '''
    for _ in range(length):
        logits, hidden = model(cur, hidden)  # logits (B,1,V)
        logits = logits[:, -1, :] / max(1e-8, temperature)
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)  # (B,1)
        ch = itos[int(next_id[0,0].item())]
        out_chars.append(ch)
        cur = next_id
    return "".join(out_chars)

# -------------------------
# 5) Training loop
# -------------------------
def train_epoch(model, dataloader, optimizer, criterion, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    hidden = None
    for xb, yb in dataloader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        logits, hidden = model(xb, hidden)
        # detach hidden to prevent backprop through entire history (stateful)
        hidden = tuple(h.detach() for h in hidden) if isinstance(hidden, tuple) else None
        B, T, V = logits.shape
        loss = criterion(logits.view(B*T, V), yb.view(B*T))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * (B * T)
    avg_loss = total_loss / (len(dataloader.dataset)*1.0)
    return avg_loss

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    hidden = None
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device); yb = yb.to(device)
            logits, hidden = model(xb, hidden)
            hidden = tuple(h.detach() for h in hidden) if isinstance(hidden, tuple) else None
            B,T,V = logits.shape
            loss = criterion(logits.view(B*T, V), yb.view(B*T))
            total_loss += loss.item() * (B*T)
    avg_loss = total_loss / (len(dataloader.dataset)*1.0)
    return avg_loss

def main(data_path="data.txt",
         seq_len=128,
         batch_size=64,
         emb_size=128,
         hidden_size=512,
         num_layers=2,
         lr=1e-3,
         epochs=10,
         device=None,
         save_dir="checkpoints"):

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    ds = CharDataset(text, seq_len)
    stoi, itos = ds.stoi, ds.itos
    vocab_size = ds.vocab_size
    print(f"Dataset size: {len(text)} chars, vocab size: {vocab_size}")

    # split simple: first 90% train, last 10% val
    split = int(len(ds)*0.9)
    indices = list(range(len(ds)))
    train_idx = indices[:split]
    val_idx = indices[split:]
    from torch.utils.data import Subset
    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=True)

    model = CharLSTM(vocab_size, emb_size, hidden_size, num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(save_dir, exist_ok=True)
    best_val = float('inf')
    for ep in range(1, epochs+1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        ppl = math.exp(val_loss) if val_loss < 20 else float('inf')
        print(f"Epoch {ep:02d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | ppl {ppl:.2f}")

        # sample text
        sample_text = sample(model, stoi, itos, device, seed_text="The ", length=300, temperature=0.8)
        print("---- sample ----")
        print(sample_text)
        print("---- end sample ----")

        # save checkpoint
        ckpt = dict(model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
                    stoi=stoi, itos=itos, ep=ep)
        torch.save(ckpt, os.path.join(save_dir, f"ckpt_ep{ep}.pt"))
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(save_dir, "best.pt"))

if __name__ == "__main__":
    # change params as needed or call main(...) with other args
    main(data_path="data.txt", seq_len=128, batch_size=128, emb_size=128, hidden_size=512, num_layers=2, lr=1e-3, epochs=20)
