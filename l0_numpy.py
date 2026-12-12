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


#Layer_norm(x) code

def layer_norm(x,gamma,beta,eps=1e-5):
    m=x.mean(axis=-1,keepdims=True)
    v= ((x-m)**2).mean(axis=-1,keepdims=True)
    temp=(x-m)/(np.sqrt(v+eps))
    return gamma*temp+beta
    


if __name__=="__main__":
    x=np.array([-1,0,1])
    print(gelu(x))



