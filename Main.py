import numpy as np
from MathsFunctions import ReLU,Sigmoid,GlorotInit,HeInit,MSEloss
from MNISTimgLoader import loadTrainImages,loadTrainLabels

# Declare network parameters
LNum = 2 #exclues input layer
InpNeur = 784
HidNeur = 16
OutNeur = 10

# Initialise Weights (Biases are 0 by default)
L1Wlim = HeInit(InpNeur)
L2Wlim = GlorotInit(HidNeur,OutNeur)

# Create Weight Matricies and Bias vectors
w1 = np.random.uniform(-L1Wlim,L1Wlim,size=(InpNeur,HidNeur))
w2 = np.random.uniform(-L2Wlim,L2Wlim,size=(HidNeur,OutNeur))
b1 = np.zeros((1,HidNeur))
b2 = np.zeros((1,OutNeur))

# Get random input layer
# input = np.random.randint(0,255,size=(28,28)).astype(np.float32) #casting to float to avoid errors
# input = input.reshape(1,InpNeur) / 255.0

# Get Real input
ALLimages = loadTrainImages()
ALLlabels = loadTrainLabels()

for i in range(0,3):
    AnImage = ALLimages[i].reshape(28,28)
    ALable = ALLlabels[i]
    input = AnImage.reshape(1,InpNeur) /255.0

    # Calculate Output
    z1 = np.matmul(input,w1) + b1
    a1 = ReLU(z1)
    z2 = np.matmul(a1,w2) + b2
    a2 = Sigmoid(z2)
    # What the output should be
    true = np.insert(np.zeros((1,9)),ALable,1).reshape(1,10) # turning the label into a matrix
    # MSE Loss
    L = MSEloss(a2,true)

    # Output Results
    pred = np.argmax(a2) # max value 
    print(f"The model predicts {pred}. The actual number is {ALable}")
    print(f"The mean squared difference is {L}")
    print("\n")

# Derivatives
dLda2 = -2*(true - a2)/10 #1x10
da2dz2 = a2*(1-a2) # 1x10

dz2da1 = w2.T # 10x16
da1dz1 = (z1>0).astype(np.float32) # 1x16

dz2dw2 = a1.T # 16x1
dz2db2 = 1 # 1x10

dz1dw1 = input.T #784x1
dz1db1 = 1 # 1x16

# Combine derivatives
dLdz2 = dLda2*da2dz2 # 1x10
dLdz1 = np.matmul(dLdz2,dz2da1)*da1dz1 # 1x16

# With respect to the weights
dLdw2 = np.matmul(dz2dw2,dLdz2) # 16x10
dLdw1 = np.matmul(dz1dw1,dLdz1) # 784x16
# With respect to the biases
dLdb2 = dLdz2*dz2db2
dLdb1 = dLdz1*dz1db1

# Update the weights and biases
lr = 0.1 # learning rate
w1 = w1 - lr*dLdw1
w2 = w2 - lr*dLdw2
b1 = b1 - lr*dLdb1
b2 = b2 - lr*dLdb2