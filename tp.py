import torch as tr

x=tr.tensor([[1,2,3],[3,3,4]])
print(tr.backends.mps.is_available())