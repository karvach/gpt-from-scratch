# GPT From Scratch

A character-level GPT language model implemented in PyTorch, Following
Karpathy's GPT from scratch tutorial.

I built this project to understand more about how transformer-based language  models work internally, from tokenization -> self-attention -> backpropagation and autoregressive text generation.

## Architecture

- Character-level tokenization
- Learnable token and positional embeddings
- Multi-head causal self-attention
- Feed-forward neural networks
- Residual connections and layer normalization
- Autoregressive text generation

## Model Configuration
| Parameter | Value |
|---|---|
| Parameters | 10.79 million |
| Embedding dimension | 384 |
| Attention heads | 6 |
| Transformer layers | 6 |
| Context length | 256 |
| Batch size | 64 |
| Training dataset | Tiny Shakespeare |
| Framework | PyTorch |

## Training Results

I experimented with two training configs.

| Experiment | Learning rate | Dropout | Best validation loss |
|---|---|---|---|
| Initial training | 3e-4 | 0.2 | 1.4866 at 3,000 steps |
| Lower learning rate and stronger dropout | 3e-5 | 0.3 | 1.5924 at 10,000 steps |


The initial model showed signs of overfitting after approximately 3,000 steps. The second configuration learned more slowly, with both training and validation loss continuing to decrease through 10,000 steps.

Training was performed on an NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM.

### Initial Training and generated text
```text
10.788929 M parameters
step 0: train loss 4.2221, val loss 4.2306
Saved checkpoint at step 500
step 500: train loss 1.7404, val loss 1.8956
Saved checkpoint at step 1000
step 1000: train loss 1.3870, val loss 1.5974
Saved checkpoint at step 1500
step 1500: train loss 1.2697, val loss 1.5307
Saved checkpoint at step 2000
step 2000: train loss 1.1843, val loss 1.5009
Saved checkpoint at step 2500
step 2500: train loss 1.1221, val loss 1.4960
Saved checkpoint at step 3000
step 3000: train loss 1.0743, val loss 1.4866
Saved checkpoint at step 3500
step 3500: train loss 1.0184, val loss 1.5071
Saved checkpoint at step 4000
step 4000: train loss 0.9603, val loss 1.5180
Saved checkpoint at step 4500
step 4500: train loss 0.9094, val loss 1.5487
step 4999: train loss 0.8587, val loss 1.5582
Saved checkpoint at step 5000
```

```
h I did, mudde it breath;
Which boding for the crowns on poor gapine their
And neat of them an enemyieless, till well
They would think they disiciple in another,
And none but being, a sleeper, Forth we are such
Most privilege burier. Cown, one of thine
truth, poor Copporatol, rup bublic, I; ay, sir, that
quarret by acquarrel in. But,
that you not proud with like, to make public sweet,
so long you so round no wronger.

PERDITA:
Methinkst he shall sight have found that on answer
Speak but to two d
```

### Second config with lower lr and 0.3 dropout
The second configuration was trained for 10,000 total steps, resuming from its own step-5,000 checkpoint.
```10.788929 M parameters
Checkpoint found! Resuming from step 5000

step 5000: train loss 1.6543, val loss 1.8335
step 6000: train loss 1.5643, val loss 1.7573
step 7000: train loss 1.4984, val loss 1.6991
step 8000: train loss 1.4476, val loss 1.6555
step 9000: train loss 1.3996, val loss 1.6160
step 9999: train loss 1.3685, val loss 1.5924

Saved checkpoint at step 10000
Took 38.99 minutes to train the GPT
```

### Second config generated text with prompt "ROMEO:"

```
ROMEO:
I am hither.

DUKE VINCENTIO:
By, Lord, see come him one of Bone.

Nurse:
Strings it is for one alrease friends daughter,
And then they have at second him be him:
The was thou sight in the living him stall,
To see up hither ere upon.

CORIOLANUS:
O but be repent me,
We can that your love against to her.
Brow.

MINIUS:
I'll know condernence.

SICINIUS:
And Do king; but for me to't;
And he, by you pite the peer with the king,
Come but with the house of Edward's love, go!

Nurse:
Thou wilt w
```

## Getting started

Install dependencies: 

```bash
uv sync
```

Train the model: 

```bash
uv run python nano_gpt.py
```

Place the Tiny Shakespeare dataset in 
'input.txt' before training.

The script saves model checkpoints and automatically resumes training if
a compatible checkpoint is present

## Additional generated text
A longer sample of 10,000 generated characters in more.txt

The generated text shows some Shakespeare-esque dialogue and structure, but not consistently coherent 

## What I Learned

Through this project, I was able to develop a deeper understanding of query, key and value projections, causal masking, multi-head attention, positional embeddings, residual connections, and the way gradients and input flow through transformer layers

I also experimented with different learning rates and dropout to observe their effect on train and validation performance.


## Acknowledgments

Based on Andrej Karpathy's [Let's Build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) tutorial and the nanoGPT implementation.

This is an educational implementation, not a production-ready language model.


