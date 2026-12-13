import numpy as np 
import torch 
from l0_numpy import gelu,layer_norm,causal_mask,softmax,matmul_loops
import pytest
#test for softmax code
from scipy.special import softmax as scipy_softmax

def test_softmax_matches_scipy():
    x = np.random.default_rng(0).standard_normal((4, 6))
    assert np.allclose(softmax(x, axis=-1), scipy_softmax(x, axis=-1), atol=1e-5)

def test_softmax_large_values():
    x = np.array([[1000.0, 1001.0]])
    out = softmax(x, axis=-1)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, scipy_softmax(x, axis=-1), atol=1e-5)

def test_softmax_rows_sum_to_one():
    x = np.random.default_rng(1).standard_normal((3, 5))
    assert np.allclose(softmax(x, axis=-1).sum(axis=-1), 1.0)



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

#test for causal mask

def test_causal_mask():
    expected = np.array([[0, -np.inf, -np.inf],
                         [0,  0,      -np.inf],
                         [0,  0,       0     ]])
    assert np.array_equal(causal_mask(3), expected)

def test_causal_mask_size_one():
    assert np.array_equal(causal_mask(1), np.array([[0.0]]))



#test for matrix multiplication comparing numPy vs normal code
def test_matmul_loops_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((2, 3))
    B = rng.standard_normal((3, 4))
    assert np.allclose(matmul_loops(A, B), A @ B, atol=1e-5)