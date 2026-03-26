from fastapi import FastAPI, UploadFile, File
import shutil
import sys
import os
from fastapi.middleware.cors import CORSMiddleware

# Access model folder
sys.path.append("../model")

from vit_model import predict
from bert_analysis import analyze
from yolo_model import detect

app = FastAPI()

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Home route
@app.get("/")
def home():
    return {"message": "Server running"}

# Image prediction (ViT)
@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    path = f"temp_{file.filename}"

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = predict(path)

    os.remove(path)

    return result

# YOLO detection
@app.post("/detect")
async def detect_image(file: UploadFile = File(...)):
    path = f"temp_{file.filename}"

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    output_path = detect(path)

    return {"output_image": output_path}

# Text analysis (BERT)
@app.post("/analyze-text")
async def analyze_text(text: str):
    return analyze(text)