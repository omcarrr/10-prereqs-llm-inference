import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

model= AutoModelForCausalLM.from_pretrained("gpt2").eval()

tok=AutoTokenizer.from_pretrained("gpt2")
prompt="The cat sat on and then she felt so sleepy"
ids=tok(prompt,return_tensors="pt").input_ids

print(ids.shape)

with torch.no_grad():
    outputs=model(ids)

print(outputs.logits.shape)
