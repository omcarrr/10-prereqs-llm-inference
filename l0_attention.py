from  l0_numpy import softmax,causal_mask
import numpy as np


Q=np.array([[1,0],[0,1],[1,1]])
K=Q
V=np.array([[1,2],[3,4],[5,6]])

X= (Q@K.T)/np.sqrt(2)
CMask=causal_mask(3)
X=X+CMask
X=softmax(X)
X=X@V
print(X)

