from transformers import pipeline

classifier = pipeline("sentiment-analysis",model="distilbert-base-uncased-finetuned-sst-2-english")

text = [
    "I loved the food",
    "The movie was not very interesting",
    "my work is not very hectic"
]

for t in text:
    out = classifier(t)[0]
    
    print(f"{t}--> {out['label']}, (score={out['score']:.3f})\n")