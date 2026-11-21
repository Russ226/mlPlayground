import torch
from torch import nn
import matplotlib.pyplot as plt

x = torch.linspace(-1,1,100)
y = 4*x + 2*x**2 + 2    

model = nn.Sequential(
    nn.Linear(100, 60),
    nn.Linear(60, 40),
    nn.ReLU(),
    nn.Linear(40, 100),
)
optimizer = torch.optim.Adam(model.parameters())

for step in range(100):
    y_pred = model(x)
    loss = nn.MSELoss()(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print(y.shape)
model.eval()
with torch.no_grad():
    prediction = model(x)

    test_x = torch.tensor([[-0.5], [0.0], [0.5]])
    test_prediction = model(x)
plt.plot(x.detach().numpy(), y.detach().numpy(), color="blue")
plt.plot(x.detach().numpy(), prediction.detach().numpy(), color="red")
plt.show()
