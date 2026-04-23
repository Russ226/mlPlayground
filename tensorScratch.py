#A logistic regression forward pass
import torch
import torch.nn.functional as F #A

y = torch.tensor([1.0]) #B
x1 = torch.tensor([1.1]) #C
w1 = torch.tensor([2.2]) #D
b = torch.tensor([0.0]) #E
z = x1 * w1 + b #F
a = torch.sigmoid(z) #G
print(a)

#Computing gradients via autograd
from torch.autograd import grad

y = torch.tensor([1.0])
x1 = torch.tensor([1.1])
w1 = torch.tensor([2.2], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)
z = x1 * w1 + b
a = torch.sigmoid(z)
#same as loss.backward()
loss = F.binary_cross_entropy(a, y)
grad_L_w1 = grad(loss, w1, retain_graph=True) #A
grad_L_b = grad(loss, b, retain_graph=True)

print(grad_L_w1)
print(grad_L_b)

#implementing multilayer neural networks
class NeuralNetwork(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs): #A
        super().__init__()
        self.layers = torch.nn.Sequential(
        # 1st hidden layer
        torch.nn.Linear(num_inputs, 30), #B
        torch.nn.ReLU(), #C
        # 2nd hidden layer
        torch.nn.Linear(30, 20), #D
        torch.nn.ReLU(),
        # output layer
        torch.nn.Linear(20, num_outputs),
        )
    def forward(self, x):
        logits = self.layers(x)
        return logits #E
    
model = NeuralNetwork(50, 3)
print(model)
num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Total number of trainable model parameters:", num_params)
print(model.layers[0].weight)
print(model.layers[0].weight.shape)
torch.manual_seed(123)
model = NeuralNetwork(50, 3)
print(model.layers[0].weight)

