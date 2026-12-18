import numpy as np

a1 = np.linspace(0, 1, 24).reshape(1,2, 3, 4)
a2 = np.linspace(1, 2, 24).reshape(2,1, 4, 3)
print(a1)
print("#####################")
print(a2)
print("#######################")
print(a1 @ a2)