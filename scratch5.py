import torch
from torch import nn
import matplotlib.pyplot as plt

torch.manual_seed(0)

SEQ_LEN = 10      # the ONLY sequence length either model ever trains on
HIDDEN = 32
VAL_RANGE = 1   # values in [-0.1, 0.1] keep sums small enough that the
                  # RNN's bounded hidden state can encode them even at T=100


def make_batch(batch_size, seq_len):
    """Random sequences with two targets:
       sum  — order-invariant accumulation
       last — order-sensitive: the value of the final element"""
    x = (torch.rand(batch_size, seq_len, 1) * 2 - 1) * VAL_RANGE
    y_sum = x.sum(dim=1)                          # (B, 1)
    y_last = x[:, -1, :]                          # (B, 1)
    return x, torch.cat([y_sum, y_last], dim=1)   # (B, 2)


class FullyConnected(nn.Module):
    """Consumes the whole sequence at once as one flat vector.
       The input layer is hard-wired to exactly SEQ_LEN features."""
    def __init__(self, seq_len, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.net(x.squeeze(-1))            # (B, T, 1) -> (B, T)


class Recurrent(nn.Module):
    """Reads one value per timestep, carrying a hidden state forward.
       The same weights execute at every step, so ANY length works."""
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x, every_step=False):
        out, _ = self.rnn(x)                      # (B, T, H)
        if every_step:
            return self.head(out)                 # a prediction after each step
        return self.head(out[:, -1])              # prediction from the final state


def train(model, x, y, steps=30000):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(steps):
        loss = nn.MSELoss()(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"    step {step:>4}: loss = {loss.item():.6f}")
    return model


x_train, y_train = make_batch(4096, SEQ_LEN)

print(f"Training both models on length-{SEQ_LEN} sequences only")
print("FCN (fixed input size):")
fcn = train(FullyConnected(SEQ_LEN), x_train, y_train)
print("RNN (weights shared across time):")
rnn = train(Recurrent(), x_train, y_train)

print("\nInput-layer parameter count")
print(f"  FCN: {SEQ_LEN} x 64 = {SEQ_LEN * 64} weights, welded to length {SEQ_LEN}")
print(f"  RNN: 1 x {HIDDEN} = {HIDDEN} weights, reused at every timestep")
print(f"  total params — FCN: {sum(p.numel() for p in fcn.parameters())}, "
      f"RNN: {sum(p.numel() for p in rnn.parameters())}")

# --- Experiment 1: what happens on unseen sequence lengths? ----------------
# The FCN cannot accept other lengths at all; we zero-pad (short) or
# truncate (long) purely so it can run, which is already unfair in its favor.
lengths = [5, 10, 20, 40, 80]
print("\nTest error on unseen sequence lengths (MAE, lower is better)")
print(f"{'length':>6} | {'FCN sum':>8} {'RNN sum':>8} | {'FCN last':>8} {'RNN last':>8}")
fcn_err, rnn_err = [], []
for T in lengths:
    x, y = make_batch(512, T)
    with torch.no_grad():
        p_rnn = rnn(x)
        x_flat = x.squeeze(-1)
        if T < SEQ_LEN:
            x_flat = torch.nn.functional.pad(x_flat, (0, SEQ_LEN - T))
        else:
            x_flat = x_flat[:, :SEQ_LEN]
        p_fcn = fcn(x_flat)
        e_f = (p_fcn - y).abs().mean(dim=0)
        e_r = (p_rnn - y).abs().mean(dim=0)
    fcn_err.append(e_f.tolist())
    rnn_err.append(e_r.tolist())
    print(f"{T:>6} | {e_f[0]:>8.4f} {e_r[0]:>8.4f} | {e_f[1]:>8.4f} {e_r[1]:>8.4f}")

# --- Experiment 2: the RNN's hidden state is a running computation ---------
# Trained only on length-10 final sums, the RNN's state after step t of a
# much longer sequence tracks the running sum — an accumulator it was never
# explicitly taught. The FCN produces exactly one number per sequence.
x_long, _ = make_batch(1, 100)
with torch.no_grad():
    running = rnn(x_long, every_step=True)[0, :, 0]          # estimate after each step
    fcn_answer = fcn(x_long[:, :SEQ_LEN].squeeze(-1))[0, 0]  # its entire output
true_running = x_long[0, :, 0].cumsum(dim=0)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].plot(lengths, [e[0] for e in fcn_err], "o-", label="FCN (pad/truncate)")
axes[0].plot(lengths, [e[0] for e in rnn_err], "s-", label="RNN (same weights)")
axes[0].set_yscale("log")
axes[0].set_title("Sum task")
axes[0].set_xlabel("sequence length")
axes[0].set_ylabel("MAE")
axes[0].legend()

axes[1].plot(lengths, [e[1] for e in fcn_err], "o-", label="FCN (pad/truncate)")
axes[1].plot(lengths, [e[1] for e in rnn_err], "s-", label="RNN (same weights)")
axes[1].set_yscale("log")
axes[1].set_title("Last-value task")
axes[1].set_xlabel("sequence length")
axes[1].set_ylabel("MAE")
axes[1].legend()

axes[2].plot(true_running.numpy(), label="true running sum")
axes[2].plot(running.numpy(), "o", ms=3, label="RNN running estimate")
axes[2].axhline(fcn_answer.item(), color="gray", ls="--", label="FCN's entire answer")
axes[2].set_title("Hidden state as running sum (trained on length 10)")
axes[2].set_xlabel("timestep")
axes[2].set_ylabel("sum so far")
axes[2].legend()

plt.tight_layout()
plt.show()
