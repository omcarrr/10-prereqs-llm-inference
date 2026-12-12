import numpy as np 
import torch 
from l0_numpy import gelu,layer_norm


#test for the GELU code
def test_gelu_matches_torch():
    x=np.linspace(-5,5,101)
    ref=torch.nn.functional.gelu(torch.tensor(x),approximate='tanh').numpy()
    assert np.allclose(gelu(x),ref,1e-5)


#test for the layer_norm code
def test_layer_norm_torch():
    rng=np.random.default_rng(0)
    x=rng.standard_normal((4,8))
    gamma = rng.standard_normal(8)
    beta = rng.standard_normal(8)
    ref = torch.nn.functional.layer_norm(
        torch.tensor(x), (8,), torch.tensor(gamma), torch.tensor(beta), eps=1e-5
    ).numpy()
    assert np.allclose(layer_norm(x, gamma, beta, eps=1e-5), ref, atol=1e-5)