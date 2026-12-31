from sys import float_repr_style

import torch
import torch.nn as nn
import torch.nn.functional as F 

torch.manual_seed(1337)

class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        # step 1 generate keys and queies
        k = self.key(x)
        q = self.query(x)

        # step 2 calculate scaled attention scores 
        scores = q @ k.transpose(-2, -1)
        scores = scores * (k.shape[-1] ** -0.5)

        # step 3 casual masking
        mask = torch.tril(torch.ones(T, T, device=x.device))

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )


        # Turn scores into attention weights
        wei = F.softmax(scores, dim=-1)

        # Weight aggregation of values

        v = self.value(x)
        out = wei @ v

        return out, wei


# three tokens, four features per token 
x = torch.randn(1, 3, 4)

head = Head(n_embd=4, head_size=2)

out , attention = head(x)

print("Input: ", x.shape )
print("output: ", out.shape)
print("attention: ", attention.shape)

print(attention)

# Here wei, which is the attention have scores for how much each token
# in the input the last token and which one to give most attention to
# Still don't what we are gonna do with the out ten
# # Input:  torch.Size([1, 3, 4])
# output:  torch.Size([1, 3, 2])
# attention:  torch.Size([1, 3, 3])
# tensor([[[0.3163, 0.0000, 0.0000],
#          [0.3395, 0.5157, 0.0000],
#          [0.3442, 0.4843, 1.0000]]], grad_fn=<SoftmaxBackward0>)
#

import matplotlib.pyplot as plt

plt.imshow(
    attention[0].detach().numpy(),
    cmap="Blues",
    vmin=0,
    vmax=1
)

plt.colorbar(label="Attention weight")
plt.xticks(range(3), ["The", "cat", "sat"])
plt.yticks(range(3), ["The", "cat", "sat"])
plt.xlabel("Key token")
plt.ylabel("Query token")
plt.title("Single Attention Head")

plt.show()
