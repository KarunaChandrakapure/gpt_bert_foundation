from transformers import AutoTokenizer , AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = "I love to"
inputs = tokenizer(prompt,return_tensors="pt")
outputs = model.generate(**inputs,max_length=50,do_sample=True,temperature=0.8,top_p=0.9)
print(tokenizer.decode(outputs[0],skip_special_tokens=True))
