import numpy as np
import pandas as pd

class Perceptron:
    def __init__(self,x,y,w1,b1,w2,b2,learning_rate):
        self.x=x
        self.y=y
        self.w1=w1
        self.b1=b1
        self.w2=w2
        self.b2=b2
        self.learning_rate=learning_rate

    def sigmoid(self,x):
        return 1/(1+np.exp(-x))
    
    def derivative_sigmoid(self,x):
        s=self.sigmoid(x)
        dv=s*(1-s)
        return dv

    def forward_propagation(self):
        z1=np.dot(self.x,self.w1)+self.b1
        a1=self.sigmoid(z1)
        z2=np.dot(a1,self.w2)+self.b2
        self.y_pred=self.sigmoid(z2)
        return self.y_pred

    def back_propagation(self):
        samples=self.y.shape[1]
        output=self.sigmoid(samples)
        hidden_output=self.sigmoid(self.x.shape[1])
        error_output=output-samples
        deriv=np.dot(error_output,self.derivative_sigmoid(output))
        error_hidden=np.dot(self.w2.T,deriv)
        dW2 = np.dot(deriv, hidden_output.T) / samples
        dW1 = np.dot(deriv, self.x.T) / samples
        self.w2 -= self.learning_rate * dW2
        self.w1 -= self.learning_rate * dW1


    def calculate_loss(self):
        mse=np.mean(np.square(self.y-self.y_pred))
        return mse


np.random.seed(0)
X = np.random.rand(5, 3)
Y = np.random.rand(5, 1)  
w1 = np.random.rand(3, 4) 
b1 = np.random.rand(1, 4)
w2 = np.random.rand(4, 1)  
b2 = np.random.rand(1, 1)
p=Perceptron(X,Y,w1,b1,w2,b2,learning_rate=0.1)
y_pred=p.forward_propagation()
print("Predicted Output:\n", y_pred)
loss = p.calculate_loss()
print("Loss:", loss)
p.back_propagation()
y_pred_new = p.forward_propagation()
print("Predicted Output After One Backpropagation:\n", y_pred_new)
print("Loss After One Backpropagation:", p.calculate_loss())


    
