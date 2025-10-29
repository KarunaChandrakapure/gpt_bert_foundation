from transformers import pipeline
import gradio as gr

generator = pipeline("text-generation",model="gpt2")

def gen(prompt):
    out = generator(prompt,max_length=80,do_sample=True,temperature=0.8, top_p=0.92)
    return out[0]['generated_text']

demo =  gr.Interface(fn=gen,inputs="text",outputs="text",title="GPT -2 demo")    
demo.launch()