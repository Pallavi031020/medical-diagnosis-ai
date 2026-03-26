# 🩺 Medical Image Diagnosis AI System

## 🚀 Overview
This project is an AI-powered medical diagnosis system that analyzes medical images and text reports using deep learning models.

It integrates:
- Vision Transformer (ViT) for image classification
- YOLOv8 for object detection
- BERT for medical text analysis
- React frontend for user interaction
- FastAPI backend for API handling

---

## 🧠 Features

### 🩻 Image Diagnosis
- Upload medical images
- Predicts disease (NORMAL / PNEUMONIA)
- Displays confidence score

### 🎯 Object Detection (YOLO)
- Detects regions in image
- Highlights areas with bounding boxes

### 🧾 Text Analysis (NLP)
- Analyze medical reports
- Sentiment / condition understanding

---

## 🛠️ Tech Stack

- Frontend: React.js
- Backend: FastAPI
- AI Models:
  - Vision Transformer (ViT)
  - YOLOv8
  - BERT (NLP)
- Libraries:
  - PyTorch
  - Transformers
  - Ultralytics (YOLO)
  - OpenCV

---

## 📂 Project Structure
medical-diagnosis/
│
├── backend/
│ └── main.py
│
├── model/
│ ├── vit_model.py
│ ├── bert_analysis.py
│ └── yolo_model.py
│
├── frontend/
│ └── src/
│ └── App.js
│
└── README.md

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository
```bash
git clone https://github.com/Pallavi031020/medical-diagnosis-ai.git
cd medical-diagnosis-ai

## 📂 Project Structure
