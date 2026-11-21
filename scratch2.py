import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)

shape = 3
x = torch.rand((shape))
y = 4*x + 2*x**2

a = torch.rand(1, requires_grad=True)
b = torch.rand(1, requires_grad=True)


optimizer = torch.optim.SGD([a, b], lr=0.01)

for step in range(500):
    optimizer.zero_grad()
    y_g = a*x + b*x**2
    loss = torch.mean((y_g - y)**2)
    loss.backward()
    optimizer.step()

    if step % 10 == 0:
        print(f"Step {step}, Loss: {loss.item()}")
y_g = a*x + b*x**2

print(x)
print(y)
print(y_g)
print(a.detach())
print(b.detach())
plt.plot(x.detach().numpy(), y_g.detach().numpy(), color="yellow")
plt.plot(x.detach().numpy(), y.detach().numpy(), color="blue")
plt.show()