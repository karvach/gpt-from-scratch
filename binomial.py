import torch
import torch.nn as nn 
import torch.nn.functional as F

with open('input.txt', 'r', encoding='utf8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
#print(''.join(chars))

# Create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i: ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Encode the entire text dataset and store it in a torch.tensor
data = torch.tensor(encode(text), dtype=torch.long)

# Split the data into train and validation sets
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# The maximum context length for predictions
torch.manual_seed(1337)
batch_size = 4
block_size = 8 

def get_batch(split):
    data = train_data if split == 'train' else val_data
    # Get random indices of data from range(len(data) - block_size) 
    # and this returns a one dimensional vector with batch_size
    # entires . The shape is 1, 4 in this case -> tensor([554475, 440444, 818210, 393552])
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # loops through all indices and then returns a block from the index
    x = torch.stack([data[i:i+block_size] for i in ix])
    # loops through all indices and then returns i + 1+block_size+1
    # here the +1 is the prediction to be made
    # a,b,c,d,e,f,g,h
    #   b,c,d,e,f,g,h,i <- target
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

# Simple Bigram Model
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B,T) tensor of integers
        logits = self.token_embedding_table(idx) # (B, T, C)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape 
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B,T) array of indicesin the current context
        for _ in range(max_new_tokens):
            # get the preds
            logits, loss = self(idx)
            # Focusing on the last time step
            logits = logits[:, -1, :] # Becomes (B, C)
            probs = F.softmax(logits, dim=1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append the sample index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)

        return idx



xb, yb = get_batch('train')
m = BigramLanguageModel(vocab_size)
logits, loss = m(xb, yb)

# print(decode(m.generate(idx = torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))

optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

batch_size = 32
for steps in range(10000):
    # sample a batch of data 
    xb , yb = get_batch('train')
    # evaluate the loss 
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())

print(decode(m.generate(idx = torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))
