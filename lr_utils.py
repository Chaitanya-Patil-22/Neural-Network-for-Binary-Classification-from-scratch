import numpy as np
import h5py

#infos
# m=209 training ex
# m=20 testing ex


def load_dataset():
    #train data-set

    train_dataset=h5py.File(r"data_set\train_catvnoncat.h5","r")
    train_set_x_orig = np.array(train_dataset["train_set_x"][:]) #load full data and convert it into np array
    train_set_y_orig = np.array(train_dataset["train_set_y"][:])

    #test data-set

    test_dataset=h5py.File(r"data_set/test_catvnoncat.h5","r")
    test_set_x_orig=np.array(test_dataset["test_set_x"][:])
    test_set_y_orig=np.array(test_dataset["test_set_y"][:])

    classes=np.array(test_dataset["list_classes"][:])

    test_set_y_orig=test_set_y_orig.reshape((1,test_set_y_orig.shape[0]))
    train_set_y_orig=train_set_y_orig.reshape((1,train_set_y_orig.shape[0]))

    return train_set_x_orig,train_set_y_orig,test_set_x_orig,test_set_y_orig,classes


def sigmoid(Z):
    return 1/(1+(np.exp(-Z)))


def relu_backward(dA,activation_cache):
    Z=activation_cache

    dZ=np.array(dA,copy=True)
    dZ[Z<=0]=0


    return dZ   


def sigmoid_backward(dA,activation_cache):
    Z=activation_cache

    s=sigmoid(Z)

    dZ= dA*s*(1-s)

    return dZ
