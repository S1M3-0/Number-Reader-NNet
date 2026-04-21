import numpy as np
from MathsFunctions import ReLU,Sigmoid,GlorotInit,HeInit,MSEloss
from MNISTimgLoader import loadTrainImages,loadTrainLabels,loadTestImages,loadTestLabels
from SaveModel import SaveParams

# Declare network parameters
LNum = 2 #exclues input layer
InpNeur = 784
HidNeur = 16
OutNeur = 10

#Declare training params
batch_size = 32
lr = 0.1
epochs = 10

# Initialise Randomly
L1lim = HeInit(InpNeur)
L2lim = GlorotInit(HidNeur,OutNeur)
w1 = np.random.uniform(-L1lim,L1lim,size=(InpNeur,HidNeur))
w2 = np.random.uniform(-L2lim,L2lim,size=(HidNeur,OutNeur))
b1 = np.zeros((1,HidNeur))
b2 = np.zeros((1,OutNeur))

# Get Training Images and Labels
ALLimages = loadTrainImages()
ALLlabels = loadTrainLabels()

for epoch in range(epochs):
    num_batches = 0
    epoch_loss = 0
    shuffled = np.random.permutation(len(ALLimages)) # this shuffles the 60000 indicies
    for i in range(0,len(ALLimages), batch_size):
        # Get indicies of images
        batch_indicies = shuffled[i:i+batch_size]
        batch_size_true = len(batch_indicies)
        # Get images and labels
        img = ALLimages[batch_indicies]#.reshape(batch_size,InpNeur) /255.0
        img = img/255
        lab = ALLlabels[batch_indicies]
        # vectorise labels
        true = np.zeros((batch_size_true,OutNeur))
        true[np.arange(batch_size_true),lab] = 1.0
        # Forward Pass
        z1 = np.matmul(img,w1) + b1
        a1 = ReLU(z1)
        z2 = np.matmul(a1,w2) + b2
        a2 = Sigmoid(z2)
        # Loss
        L = MSEloss(a2,true)
        epoch_loss = epoch_loss + L
        num_batches = num_batches + 1
        # Derivatives
        dLda2 = -2*(true - a2)/10 #1x10
        da2dz2 = a2*(1-a2) # 1x10
        dz2da1 = w2.T # 10x16
        da1dz1 = (z1>0).astype(np.float32) # 1x16
        dz2dw2 = a1.T # 16x1
        dz2db2 = 1 # 1x10
        dz1dw1 = img.T #784x1
        dz1db1 = 1 # 1x16
        # Combine derivatives
        dLdz2 = dLda2*da2dz2 # 1x10
        dLdz1 = np.matmul(dLdz2,dz2da1)*da1dz1 # 1x16
        # With respect to the weights
        dw2 = np.matmul(dz2dw2,dLdz2) # 16x10
        dw1 = np.matmul(dz1dw1,dLdz1) # 784x16
        # With respect to the biases
        db2 = np.mean(dLdz2*dz2db2,keepdims=True)
        db1 = np.mean(dLdz1*dz1db1, keepdims=True)
        # Update Params
        w1 = w1 - lr*dw1
        w2 = w2 - lr*dw2
        b1 = b1 - lr*db1
        b2 = b2 - lr*db2
    # compute avarages
    avg_loss = epoch_loss/num_batches
    print(f"Epoch {epoch} Avarage loss is {avg_loss}")

# print(f"Layer 1 weights {w1} \n\n Layer 1 Biases {b1} \n\n\n Layer 2 weights {w2} \n\n Layer 2 Biases {b2}")

# Test with a few predictions
all_test_img = loadTestImages()
all_test_lab = loadTestLabels()
correct = 0 

for i in range(0,len(all_test_img)):
    AnImage = all_test_img[i].reshape(28,28)
    ALable = all_test_lab[i]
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
    actual = np.argmax(true)

    if pred == actual:
        correct += 1
    #print(f"The model predicts {pred}. The actual number is {ALable}")
    #print("\n")

accuracy = (correct/10000) * 100
print(f"The accuracy of the model is {accuracy}%")

SaveParams(w1,w2,b1,b2)