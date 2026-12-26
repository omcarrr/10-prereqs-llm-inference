import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

model= AutoModelForCausalLM.from_pretrained("gpt2").eval()

tok=AutoTokenizer.from_pretrained("gpt2")
prompts=["The cat sat on","two plus two is..","macOs is built on..","ben Tennyson was a","Color of sky is blue"]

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

def timed_generate(prompt,n_new):
    ids=tok(prompt,return_tensors="pt").input_ids
    times=[]
    with torch.no_grad():
        for i in range (n_new):
            start=time.perf_counter()
            logits=model(ids).logits
            next_score=logits[:,-1,:]
            next_id=next_score.argmax(dim=1,keepdim=True)
            ids=torch.cat([ids,next_id],dim=1)
            end=time.perf_counter()
            times.append((end-start)*1000)

    return ids,times

timed_generate("The cat sat on",5) #warmup step
ids,times=timed_generate("The cat sat on",100)
steps=range(1,len(times)+1)
plt.plot(steps,times)
plt.xlabel("step (new token number)")
plt.ylabel("time per step(ms)")
plt.title("GPT-2 without cache (MEASURED)")
# plt.savefig("l0_timing.png")
# plt.show()  
#above line is hidden bcuz of next part to run smooth

def sample_generate(prompt,n_new,temperature):
    ids=tok(prompt,return_tensors="pt").input_ids
    with torch.no_grad():
        for i in range(n_new):
            logits=model(ids).logits
            next_score=logits[:,-1,:]
            scaled= next_score/temperature
            probs=torch.softmax(scaled,dim=-1)
            next_id=torch.multinomial(probs,num_samples=1)
            ids= torch.cat([ids,next_id],dim=1)
    return ids


print("\n--------------------------------------------------")
print("\n Task 6 , taking random scores using temperature parameter")
for t in [0.2, 1.5]:
    out = sample_generate("The cat sat on", 20, t)
    print(t, "->", tok.decode(out[0]))


print("\n--------------------------------------------------")
print(model.config.n_layer, model.config.n_head, model.config.n_embd)
print(sum(p.numel() for p in model.parameters()))