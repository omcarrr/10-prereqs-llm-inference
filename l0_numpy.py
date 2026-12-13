import numpy as np 


#creating a softmax
def softmax(x,axis=-1):
    e=np.exp(x-x.max(axis=axis , keepdims=True))
    return e/e.sum(axis=axis,keepdims=True)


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


#causal mask
#test for causal mask
def causal_mask(n):

    x=np.ones([n,n])
    x=np.triu(x,k=1)
    x=np.where(x==1,-np.inf,0.0)
    return x

'''
alternate approach for this is
 
def causal_mask(n):

    x=np.full((n,n),-np.inf) 
    x=np.triu(x,k=1)
    return x

'''

#matrix multiplication using loops
def matmul_loops(a,b):
    m,n=np.shape(a)
    g,k=np.shape(b)
    if(n!=g):
        return 
    x=np.zeros((m,k))
    #a@b
    for i in range(m):
        for j in range(k):
            for u in range(g):
                x[i][j]+=a[i][u]*b[u][j]
    return x

if __name__=="__main__":
    x=np.array([[1,2,3],[5,4,2]]) #2x3
    y=np.array([[1,2,3,4],[4,3,5,2],[6,6,7,8]]) #3x4

    print(matmul_loops(x,y))




