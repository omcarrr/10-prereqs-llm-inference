import numpy as np 
import torch 
from l0_numpy import gelu

def test_gelu_matches_torch():
    x=np.linspace(-5,5,101)
    ref=torch.nn.functional.gelu(torch.tensor(x),approximate='tanh').numpy()
    assert np.allclose(gelu(x),ref,1e-5)