import numpy as np
import pandas as pd

data = pd.read_csv("mnist_test.csv")
X = data.drop(columns=["label"])  
Y = data["label"]


def one_hot_encode(labels):
    num_classes = 10
    num_samples = labels.size
    
    ohe_matrix = np.zeros((num_samples, num_classes))
    
    ohe_matrix[np.arange(num_samples), labels.astype(int)] = 1
    return ohe_matrix 

def prepare_data_manual(X,Y):
    X = X.values.astype(np.float32)
    Y = Y.values.astype(np.float32)    
 
    Y_train_labels = Y[:8000]
    Y_test_labels = Y[8000:10000]
    
    x_train = X[:8000]
    x_test = X[8000:10000]

    x_train_norm = x_train / 255.0
    x_test_norm = x_test / 255.0

    y_train = one_hot_encode(Y_train_labels)
    y_test = one_hot_encode(Y_test_labels)

    X_train = x_train_norm.T
    X_test = x_test_norm.T
    Y_train = y_train.T
    Y_test = y_test.T
    
    return X_train, X_test, Y_train, Y_test, Y_train_labels, Y_test_labels

def params(X_train, Y_train):
    #784 64 32 10
    n1 = 64
    n2 = 32
    parameters = {
        "w1": np.random.randn(n1, X_train.shape[0]) * 0.1, 
        "b1": np.zeros((n1, 1)),
        
        "w2": np.random.randn(n2, n1) * 0.1,
        "b2": np.zeros((n2, 1)),
        
        "w3": np.random.randn(Y_train.shape[0], n2) * 0.1,
        "b3": np.zeros((Y_train.shape[0], 1))
    }
    return parameters

def relu(Z):
    A = np.maximum(0, Z)
    return A

def softmax(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    A = exp_Z / np.sum(exp_Z, axis=0, keepdims=True)
    return A

def forward(x_train,parameters):
    Z1 = np.dot(parameters["w1"],x_train) + parameters["b1"]
    A1 = relu(Z1)
    Z2 = np.dot(parameters["w2"],A1) + parameters["b2"]
    A2 = relu(Z2)
    Z3 = np.dot(parameters["w3"],A2) + parameters["b3"]
    A3 = softmax(Z3)
    cache = {"Z1": Z1,
             "A1": A1,
             "Z2": Z2,
             "A2": A2,
             "Z3": Z3,
             "A3": A3}
    
    return A3, cache  

def backward(parameters, cache, x_train, y_train):
    m = x_train.shape[1]

    dZ3 = cache["A3"] - y_train
    dW3 = np.dot(dZ3, cache["A2"].T) / m
    db3 = np.sum(dZ3, axis=1, keepdims=True) / m

    dA2 = np.dot(parameters["w3"].T, dZ3)
    dZ2 = dA2 * (cache["Z2"] > 0)
    dW2 = np.dot(dZ2, cache["A1"].T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dA1 = np.dot(parameters["w2"].T, dZ2)
    dZ1 = dA1 * (cache["Z1"] > 0)
    dW1 = np.dot(dZ1, x_train.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m
    
    grads = {
        "dweight1": dW1,"dbias1": db1,
        "dweight2": dW2,"dbias2": db2,
        "dweight3": dW3,"dbias3": db3}
    return grads

def update(parameters, grads, learning_rate = 0.01):
    parameters = {"w1": parameters["w1"]-learning_rate*grads["dweight1"],
                  "b1": parameters["b1"]-learning_rate*grads["dbias1"],
                  "w2": parameters["w2"]-learning_rate*grads["dweight2"],
                  "b2": parameters["b2"]-learning_rate*grads["dbias2"],
                  "w3": parameters["w3"]-learning_rate*grads["dweight3"],
                  "b3": parameters["b3"]-learning_rate*grads["dbias3"]}
    return parameters

def train_model(X_train, Y_train, Y_train_labels, learning_rate=0.1, epochs=1000):
    parameters = params(X_train, Y_train)
    for i in range(epochs):
        A3, cache = forward(X_train, parameters)
        grads = backward(parameters, cache, X_train, Y_train)
        parameters = update(parameters, grads, learning_rate)
        
        if i % 100 == 0 or i == epochs - 1:
            predictions = np.argmax(A3, axis=0)
            accuracy = np.mean(predictions == Y_train_labels) * 100
            accuracy = round(accuracy, 2)
            print(f"Epoch {i}:{accuracy}%")
            
    return parameters

X_train, X_test, Y_train, Y_test, Y_train_labels, Y_test_labels = prepare_data_manual(X, Y)
optimized_parameters = train_model(X_train, Y_train, Y_train_labels, learning_rate=0.1, epochs=1000)


A3,cache = forward(X_test, optimized_parameters)
test_predictions = np.argmax(A3, axis=0)
test_accuracy = np.mean(test_predictions == Y_test_labels) * 100
print(test_accuracy)
















