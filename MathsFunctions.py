import numpy as np
# MATHS FUNCTIONS !!!!!

def ReLU(matrix):
     return np.maximum(matrix,0)

def Sigmoid(x):
    return np.reciprocal(1 + np.exp(-x))

# Note, np.reciprocal ONLY works on floats not integers 

 # Normalised Glorot/Xavier Initialisation used for Sigmoid
def GlorotInit(FanIN,FanOUT):
     return np.sqrt(6*np.reciprocal(float(FanIN + FanOUT)))

 # Normalised He Initialisation used for ReLU
def HeInit(FanIN):
     return np.sqrt(2*np.reciprocal(float(FanIN)))

def MSEloss(predictions,trueVal):
     SquareDiff = (trueVal-predictions)**2
     return np.mean(SquareDiff)
