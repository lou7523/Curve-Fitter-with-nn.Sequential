import torch                    
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)                            #makes the randomness always the same
x = torch.linspace(-3, 3, 200)                  #tensor 1-D of size 200 that starts with -3 and ends in 3
print(x.shape)                                  #prints the size of x wich is 200
x = torch.reshape(x, (200, 1))                  #turns x into a 2D sensor
y = torch.sin(x) + (torch.randn(200, 1)*0.1)    #what the computer will try to figure it out plus some noise
print(x.shape)                                  #prints x as a 2D matrix
print(y.shape)                                  #prints t as a 2D matrix

fig, ax = plt.subplots()
ax.scatter(x, y, s=10)                                #draws on the graph each dot corresponding to x, y, s = size of each dot
ax.set_title("Gráfico do Seno")     
plt.show()                                      #pauses the program until the windows is closed

rede = nn.Sequential(
    nn.Linear(1, 32), 
    nn.ReLU(), 
    nn.Linear(32,32), 
    nn.ReLU(), 
    nn.Linear(32, 1)
)

print(rede)

#shape will be 200, 1 because its the same x as before
print(rede(x).shape)

#nn.Linear(1, 32), 1 is the size of each input sample and the 32 is the size output
#nn.ReLu on positive numbers it doesnt change them, but with negative numbers it turns them into 0