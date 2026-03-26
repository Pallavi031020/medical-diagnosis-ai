from transformers import pipeline

nlp = pipeline("sentiment-analysis")

def analyze(text):
    return nlp(text)