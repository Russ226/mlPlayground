import torch
from torch import nn
import matplotlib.pyplot as plt
import math
def known(x):
    return 4*x + 2*x**2 + 2 + torch.sin(x) + torch.cos(x)
x = torch.rand(1000, 16) 
y = known(x)
class SinCosEncoder(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, out_features: int):
        super().__init__()
        # Concatenating sin and cos doubles the input feature dimension
        self.net = nn.Sequential(
            nn.Linear(in_features * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim *2),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is expected in radians, shape: (batch_size, in_features)
        sin_cos_features = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        return self.net(sin_cos_features)


model = nn.Sequential(
    nn.Linear(16, 60),
    nn.ReLU(),
    nn.Linear(60, 40),
    SinCosEncoder(in_features=40, hidden_dim=32, out_features=40),
    nn.Linear(40, 16),  
)
optimizer = torch.optim.Adam(model.parameters())

for step in range(10000):
    y_pred = model(x)
    loss = nn.MSELoss()(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 1000 == 0:
        print(f"Step {step}: Loss = {loss.item()}")

x_2 = torch.rand(1000, 16)
x_3 = torch.rand(1000, 16)
y_2 = known(x_2)
y_3 = known(x_3)

x_all = torch.cat([x, x_2, x_3], dim=0)   # (3000, 16)
y_all = torch.cat([y, y_2, y_3], dim=0)   # (3000, 16)

model.eval()
with torch.no_grad():
    prediction = model(x_all)

# Flatten to 1D: every (x, y) pair is one point of the same curve y = 4x + 2x^2 + 2
x_flat = x_all.flatten().numpy()
y_flat = y_all.flatten().numpy()
pred_flat = prediction.flatten().numpy()

order = x_flat.argsort()  # sort by x so the prediction line is drawn left-to-right
plt.scatter(x_flat, y_flat, s=8, color="green", label="data")
plt.plot(x_flat[order], pred_flat[order], color="orange", label="prediction")
plt.legend()
plt.show()