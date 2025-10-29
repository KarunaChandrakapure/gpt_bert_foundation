from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
print(tok.tokenize("Transformers are amazing !"))
print(tok("Transformers are amazing!",return_tensors='pt'))