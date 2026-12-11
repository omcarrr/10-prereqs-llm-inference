import numpy as np 


#creating a softmax
def softmax(x):
    e=np.exp(x-x.max(axis=-1 , keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


#ok now for the GeLU
#ANALYIC -1 -> -0.159  ,0 -> 0  , 1 -> 0,841 BY FORMULA 
#0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)
def gelu(x):
    g= x+0.044715*x**3
    c= np.sqrt(2/np.pi)
    t=np.tanh(c*g)
    return 0.5 * x * (1+t)
if __name__=="__main__":
    x=np.array([-1,0,1])
    print(gelu(x))



