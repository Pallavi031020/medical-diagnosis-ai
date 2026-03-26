from transformers import AutoImageProcessor, ViTForImageClassification
from PIL import Image
import torch
import torch.nn.functional as F

model_name = "google/vit-base-patch16-224"

processor = AutoImageProcessor.from_pretrained(model_name)
model = ViTForImageClassification.from_pretrained(model_name)

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)
    confidence, predicted_class = torch.max(probs, dim=1)

    # Fake medical logic
    if predicted_class.item() % 2 == 0:
        label = "NORMAL"
    else:
        label = "PNEUMONIA"

    return {
        "label": label,
        "confidence": round(confidence.item() * 100, 2)
    }