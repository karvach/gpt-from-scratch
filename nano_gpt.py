import torch
import torch.nn as nn
from torch.nn import functional as F
from pathlib import Path
import time
from tqdm.auto import tqdm


# Hyper parameters
batch_size = 64 # How many independent sequences will be processed in parallel?
block_size = 256 # what is the maximum context length for prediction?
max_iters = 10000
eval_interval = 500
learning_rate = 3e-5
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.3
save_interval = 500

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# All the unique charaters that occur in the text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# Create a mapping from characters to integers
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l ])

data = torch.tensor(encode(text), dtype=torch.long )
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    # Generate a samll batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i  in ix])
    x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out



class Head(nn.Module):
    # One head of self-attention
    
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # input of size (batch, time-step, channels)
        # output of size(batch, time-step, head_size)
        B, T, C  = x.shape
        k = self.key(x) # (B, T, hs)
        q = self.query(x) #(B, T, hs)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) #(B, T, T)
        wei = self.dropout(wei)
        # Perform weighted aggregation of values
        v = self.value(x)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
     # Multiple heads of attention in parallel

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    # Simle linear layer followed by a non linear layer like ReLU or GeLU
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    # A block of transformer, attention layer followed by 
    # FeedForward with normalization before each and residual connection
    # after each, "communication followed by computation"
    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension,
        # n_head: the numbero of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    
    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token
        # from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        # Final layer norm after the transformer blocks
        self.ln_f = nn.LayerNorm(n_embd)
        # 384 -> 65
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # Better starting  init, which initializes the weights from a 
        # normal distribution with mean 0 and standard deviation of
        # 0.02, and sets any bias to zero
        # self.apply(fn) runs fn recusively on every submodule in
        # self.children() and then on self, returning self
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B, T) tensor of integers
        tok_emd = self.token_embedding_table(idx)
        # (T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        # combining the position_embedding_table and token embedding
        # addition preserves the dimensions unlike concat
        x = tok_emd + pos_emb # (B,T,C)
        x = self.blocks(x)  # (B,T,C)
        x = self.ln_f(x)  # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context 
        for _ in range(max_new_tokens):
            # crop idx to the last block size
            idx_cond = idx[:, -block_size:]
            # get the prediction
            logits, loss = self(idx_cond)
            # Focus on the last time step
            logits = logits[:, -1, :] # Becomes (B, C)
            # apply softmax to get probs
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

def save_checkpoint(model, optimizer, step):
    Path("checkpoints").mkdir(exist_ok=True)

    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "block_size": block_size,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "dropout": dropout,
        },
        "chars": chars,
    }

    torch.save(checkpoint, "checkpoints/gpt_latest.pt")
    tqdm.write(f"Saved checkpoint at step {step}")

def main():
    model = GPTLanguageModel().to(device)
    # print the number of parameters in the model
    print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')

    # optim 
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Load the previously trained model
    start_step = 0 # Start from scratch by default
    
    checkpoint_path = Path("checkpoints/gpt_latest.pt")
    
    # Resume only if checkpoint already exists
    if checkpoint_path.exists():
        checkpoint = torch.load(
            "checkpoints/gpt_latest.pt",
            map_location=device,
            weights_only=True
        )

    # Check that the model architecture matches
        saved_config = checkpoint["config"]

        assert saved_config["vocab_size"] == vocab_size
        assert saved_config["block_size"] == block_size
        assert saved_config["n_embd"] == n_embd
        assert saved_config["n_head"] == n_head
        assert saved_config["n_layer"] == n_layer
        assert checkpoint["chars"] == chars
        if "dropout" in saved_config:
            assert saved_config["dropout"] == dropout

        # Restore the trained weights
        model.load_state_dict(checkpoint["model_state_dict"])

        # Restore AdamW's optmizer state
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Get the iter where we stopped
        start_step = checkpoint["step"]

        print(f"checkpoint found! Resuming form step {start_step}")

    else:
        print("No checkpoint found. Starting from step 0")

    start = time.perf_counter()

    for iter in tqdm(range(start_step, max_iters), desc="Training GPT"):
        # evaluate loss on train and val sets once in a while
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss(model)
            tqdm.write(
                f"step {iter}: "
                f"train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )
        
        # sample a batch of data 
        xb, yb = get_batch('train')

        # evaluate the loss 
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        completed_steps = iter + 1

        if completed_steps % save_interval == 0:
            save_checkpoint( model, optimizer, completed_steps)


    # Save after final iteration too
    if max_iters > start_step and max_iters % save_interval != 0:
        save_checkpoint(model, optimizer, max_iters)

    elapsed = time.perf_counter() - start 

    print(f"\nTook {elapsed / 60:.2f} minutes to train the gpt\n")

    # generate form the model
    model.eval()
    # ---start with a new line---
    #context = torch.zeros((1, 1), dtype=torch.long, device=device)
    # ---start with a prompt---
    prompt = "ROMEO:"
    unknown_chars = sorted(set(prompt) - set(stoi.keys()))

    if unknown_chars:
        raise ValueError(f"Characters not in vocabulary: {unknown_chars}")

    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    with torch.inference_mode():
        generated = model.generate(context, max_new_tokens=10000)

    generated_text = decode(generated[0].cpu().tolist())

    print(generated_text[:500])

    with open("more.txt", "w", encoding="utf-8") as f:
        f.write(generated_text)


if __name__ == "__main__":
    main()



