import numpy as np
from MathsFunctions import ReLU,Sigmoid
from MNISTimgLoader import loadTrainImages,loadTrainLabels
from LoadModel import LoadParams

# Declare network parameters
LNum = 2 #exclues input layer
InpNeur = 784
HidNeur = 16
OutNeur = 10

# Load Weight Matricies and Bias vectors
params = LoadParams()
w1 = params[0]
b1 = params[1]
w2 = params[2]
b2 = params[3]

# Get Real input
ALLimages = loadTrainImages()
ALLlabels = loadTrainLabels()

for i in range(0,10):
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
    # Output Results
    pred = np.argmax(a2) # max value 
    print(f"The model predicts {pred}. The actual number is {ALable}")