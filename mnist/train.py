"""MNIST MLP — data is loaded for you. You build the network.

Run it:        python train.py
Tinker live:   python -i train.py   (runs, then drops you into a REPL with
                                      Xtr, Ytr, etc. still in memory)
"""
import torch
import torch.nn.functional as F
from torchvision import datasets

# --- data ------------------------------------------------------------------
# First run downloads ~10MB into ./data, then it's cached. Everything lives in
# RAM as plain tensors (no DataLoader) — same style as makemore, so you index
# minibatches yourself with `ix`.
train = datasets.MNIST("data", train=True,  download=True)
test  = datasets.MNIST("data", train=False, download=True)

Xtr = train.data.float().view(-1, 784) / 255.0   # (60000, 784), pixels in [0,1]
Ytr = train.targets                               # (60000,), labels 0–9
Xte = test.data.float().view(-1, 784) / 255.0     # (10000, 784)
Yte = test.targets                                # (10000,)

# --- confirm it loaded -----------------------------------------------------
print("Xtr", tuple(Xtr.shape), "Ytr", tuple(Ytr.shape))
print("Xte", tuple(Xte.shape), "Yte", tuple(Yte.shape))
print("pixel range", float(Xtr.min()), "to", float(Xtr.max()))

# render one digit as ASCII so you can SEE the data is real
img, label = Xtr[0].view(28, 28), int(Ytr[0])
print(f"\nXtr[0] is a {label}:")
for row in img:
    print("".join("#" if p > 0.5 else " " for p in row))

# --- YOUR NETWORK GOES HERE ------------------------------------------------
# You have everything makemore needs, just with pixels instead of char embeds:
#
#   W1 = torch.randn(784, n_hidden) * ...   ; b1 = torch.zeros(n_hidden)
#   W2 = torch.randn(n_hidden, 10)  * ...   ; b2 = torch.zeros(10)
#   parameters = [W1, b1, W2, b2]; for p: p.requires_grad = True
#
#   for step in range(N):                 # <-- this for-loop IS "re-running a cell"
#       ix = torch.randint(0, Xtr.shape[0], (batch_size,))
#       h = torch.tanh(Xtr[ix] @ W1 + b1)
#       logits = h @ W2 + b2
#       loss = F.cross_entropy(logits, Ytr[ix])
#       for p in parameters: p.grad = None
#       loss.backward()
#       for p in parameters: p.data += -lr * p.grad
#
# Then a @torch.no_grad() accuracy check on Xte/Yte.  ~97% is the target.
