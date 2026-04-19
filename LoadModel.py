#Load model params
import numpy

def LoadParams():
    f = open("model_params.npy","rb")
    l1w = numpy.load(f)
    l1b = numpy.load(f)
    l2w = numpy.load(f)
    l2b = numpy.load(f)
    f.close()
    return l1w,l1b,l2w,l2b