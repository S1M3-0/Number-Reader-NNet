# MNIST image handler

import numpy as np
def loadTrainImages():
    file = open("MNIST/train-images.idx3-ubyte","rb") #open file in read binary moode
    data = np.fromfile(file,dtype=np.uint8) #open with numpy and specify the datatype (unsigned 8 bit integers)
    #read Header
    Header = data[:16].view(dtype=">u4") #??
    magic = Header[0]
    numim = Header[1]
    row = Header[2]
    col = Header[3]
    file.close()
    #check
    if magic == 2051 and numim == 60000 and row == 28 and col == 28:
        #Open image data
        images = data[16:].reshape(numim,row*col).astype(np.float32)
        return images
    else:
        return False

def loadTrainLabels():
    file = open("MNIST/train-labels.idx1-ubyte","rb")
    data = np.fromfile(file,dtype=np.uint8)
    #read header
    header = data[:8].view(dtype=">u4")
    magic = header[0]
    numlab = header[1]
    file.close()
    # Check
    if magic == 2049 and numlab == 60000:
        #read Labels
        labels = data[8:].astype(np.int32)
        return labels
    else:
        return False

def loadTestImages():
    file = open("MNIST/t10k-images.idx3-ubyte","rb") #open file in read binary moode
    data = np.fromfile(file,dtype=np.uint8) #open with numpy and specify the datatype (unsigned 8 bit integers)
    #read Header
    Header = data[:16].view(dtype=">u4") #??
    magic = Header[0]
    numim = Header[1]
    row = Header[2]
    col = Header[3]
    file.close()
    #check
    if magic == 2051 and numim == 10000 and row == 28 and col == 28:
        #Open image data
        images = data[16:].reshape(numim,row*col).astype(np.float32)
        return images
    else:
        return False

def loadTestLabels():
    file = open("MNIST/t10k-labels.idx1-ubyte","rb")
    data = np.fromfile(file,dtype=np.uint8)
    #read header
    header = data[:8].view(dtype=">u4")
    magic = header[0]
    numlab = header[1]
    file.close()
    # Check
    if magic == 2049 and numlab == 10000:
        #read Labels
        labels = data[8:].astype(np.int32)
        return labels
    else:
        return False