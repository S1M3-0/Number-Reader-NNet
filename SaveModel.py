#Save model params
import numpy

def SaveParams(L1weights,L2weights,L1bias,L2bias):
    while True:
        store = input("Do you want to store these parameters Y/n: ")
        if store.lower() == "y":
            f = open("Trained-Models/model_params.npy", "wb")
            numpy.save(f,L1weights)
            numpy.save(f,L1bias)
            numpy.save(f,L2weights)
            numpy.save(f,L2bias)
            f.close()
            break
        elif store.lower() == "n":
            print("Goodbye")
            break
        print("\n invalid response, try again")