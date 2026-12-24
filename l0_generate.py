import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

model= AutoModelForCausalLM.from_pretrained("gpt2").eval()

tok=AutoTokenizer.from_pretrained("gpt2")
prompts=["The cat sat on"]

def my_generate(prompt,n_new):
    
    ids=tok(prompt,return_tensors="pt").input_ids
    with torch.no_grad():
        for i in range(n_new):
            logits=model(ids).logits
            next_score=logits[:,-1,:]
            next_id=next_score.argmax(dim=1,keepdim=True)
            ids= torch.cat([ids,next_id],dim=1)
    return ids

out=my_generate("The cat sat on",10)
print("\n-------------------------------------------------")
print("\nMY generate function here : ")
print(out.shape)
print(tok.decode(out[0]))
print("\n-------------------------------------------------")
print("\n\nComparing :My Generate vs GPT-2 .generate() output here\n")

n=20
for p in prompts:
    mine=my_generate(p,n)
    ids=tok(p,return_tensors="pt").input_ids
    official=model.generate(ids,max_new_tokens=n,do_sample=False, pad_token_id=tok.eos_token_id)
    print (p,"->",torch.equal(mine,official))

print("\n")
print("\n-------------------------------------------------")
print("Task 5: Time each step")

import time
import matplotlib.pyplot as plt


