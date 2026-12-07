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

rede = nn.Sequential(
    nn.Linear(1, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),  
    nn.Linear(32, 1)
)

print(rede)

#shape will be 200, 1 because its the same x as before
print(rede(x).shape)

#nn.Linear(1, 32), 1 is the size of each input sample and the 32 is the size output
#nn.ReLu on positive numbers it doesnt change them, but with negative numbers it turns them into 0

#Training with Adam and smooth_l1_loss
#Why not SGD? Well SGD is basically weight = weight - lr * gradient, so its the same lr for every weight
#but diffrent weights have diffrent needs, some weights have huge gradients and some have tiny, so 
#a single lr will overshoot some and undershoot others. Well Adam is diffrent, it has momentum, so it 
#remembers the average of diffrent gradients, so if its been heading in the same direction for a time, 
#it speeds up, and if the gradient keeps changing abruplty, it slows down auto and its adaptive for each
#weight

optimizer = torch.optim.Adam(rede.parameters(), lr=0.01)
#rede.parameters() hands all of the weights and bias to Adam so it auto adjustes

history = []

plt.ion()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

with torch.no_grad():
    prediction = rede(x)

ax1.scatter(x, y, label="dados")
line, = ax1.plot(x, prediction, color="red", label="rede")
ax1.set_title("Rede")
ax1.legend()

curve, = ax2.plot([], [])
ax2.set_title("Learning Curve")
ax2.set_yscale("log")

for epoch in range(2001):
    y_pred = rede(x)
    loss = F.smooth_l1_loss(y_pred, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    history.append(loss.item())

    if epoch % 5 == 0:
        with torch.no_grad():
            prediction = rede(x)
            
        line.set_ydata(prediction)
        curve.set_data(range(len(history)), history)
        ax2.relim()
        ax2.autoscale_view()
        plt.pause(0.01)

    if epoch % 200 == 0:
        print(epoch, loss.item())

plt.ioff()
plt.show()

#when you remove both ReLUs the neural network doesnt know how to bend so it can only learn in straigth lines

#when nn.Linear becomes (1,2) and (2, 2) and (2, 1) it makes the curve more sharp

#if we chang from Adam to SGD the loss is 0.01 when for Adam is 0.004 and the network doesnt the as good as fast as Adam

#with lr=0.1 the learning curve bounces a lot!