import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

model= AutoModelForCausalLM.from_pretrained("gpt2").eval()

tok=AutoTokenizer.from_pretrained("gpt2")
prompt="The cat sat on and then she felt so sleepy"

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
print(out.shape)
print(tok.decode(out[0]))