import torch 
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import Subset
import os

# build vocabulary
def build_vocab(text):
    stoi = {key:value for key, value in enumerate(text)}
    itos = {key:value for value, key in enumerate(text)}
    return stoi, itos

# setting the dataset
class CharDataSet(Dataset):
    def __init__(self, text, seq_len):
        self.text = text
        self.seq_len = seq_len
        self.stoi, self.itos = build_vocab(text)
        self.vocab_size = len(self.itos)
        self.data = torch.tensor([i for i in self.itos.keys()], dtype=torch.long)

    def __len__(self):
        return max(0, len(self.text - self.seq_len))

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.seq_len]
        y = self.data[idx + 1 : idx + 1 + self.seq_len]
        return x, y

# create the model

class Prakash():
    def __init__(self, vocab_size, seq_len = 128, num_layers = 2, dropout = 0.2, hidenn_size = 512):
        super().__init__()
        
        self.embedding = nn.Embedding()
        self.lstm = nn.LSTM()
        self.fc = nn.Linear()


    def forward(self, x, hidden = None):
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        logits = self.fc(out)
        return logits, hidden

@torch.no_grad()
def sample(model, dataloader, device, seed_text = "The", length = 400, temperature = 1.0):
    model.eval()
    stoi = dataloader.dataset.stoi
    inputs_ids = torch.tensor([stoi.get(ch, 0) for ch in seed_text], dtype=torch.long).to(device)
    hidden = None
    

def train(model, dataloader, optimizer, loss_fn, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    hidden = None
    for x,y in dataloader:  
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits, hidden = model(x, hidden)

        hidden = tuple(h.detach() for h in hidden) if isinstance(hidden, tuple) else None
        B, T, V = logits.shape
        loss = loss_fn(logits.view(B * T, V), y.view(B * T))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.items() * (B * T)
    avg_loss = total_loss / len(dataloader.dataset) * 1.0
    return avg_loss

@torch.no_grad()
def evaluate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    hidden = None
    for x,y in dataloader:
        x, y = x.to(device), y.to(device)
        logits, hidden = model(x, hidden)
        hidden = tuple(h.detach for h in hidden) if isinstance(hidden, tuple) else None
        B, T, V = logits.shape
        loss = loss_fn(logits.view(B*T, V), y.view(B*T))
        total_loss += loss.item() * (B*T)

    avg_loss += total_loss / len(dataloader.dataset) * 1.0
    return avg_loss 
                       


def main(path_dir, seq_len = 128, batch_size = 64, emb_size = 128, hidden_size = 512, lr = 1e-3,num_layers = 2, device = None, epochs = 10, save_dir = "checkpoints"):
    text = read_from_text_file(path_dir)
    seq_len = 128
    data = CharDataSet(text, seq_len)
    
    stoi, itos = data.stoi, data.itos
    vocab_size = len(data.vocab_size)
    text = len(data)

    print(f"Dataset size: {len(text)} chars, vocab size: {vocab_size}")

    split = int(len(vocab_size) * 0.8)
    indices = len(range(vocab_size))
    train_idx = indices[:split]
    test_idx = indices[split:]

    train_ds = Subset(data, train_idx)
    test_ds = Subset(data, test_idx)

    train_dl = DataLoader(train_ds, shuffle=True, batch_size=batch_size, drop_last=True)
    test_dl = DataLoader(test_ds, shuffle=False, batch_size=batch_size, drop_last=True)

    model = Prakash(vocab_size=vocab_size).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr = lr)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs(save_dir, exist_ok=True)
    best_val = float('inf')
    for epoch in range(1, epoch+1):
        train_loss = train_loss()
        test_loss = test_loss()

if __name__ == "__main__":
    main()


def read_from_text_file(path_dir):
    with open(path_dir, 'r', encoding = "utf-8") as f:
        text = f.read()
    return text