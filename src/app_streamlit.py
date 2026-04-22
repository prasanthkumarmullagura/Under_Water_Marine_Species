import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
import os
from ultralytics import YOLO

st.set_page_config(page_title="Marine Creatures Classifier", layout="centered")
st.title("🌊 Marine AI Classifier (23 Species)")
st.write("Upload an image of a marine creature to classify it.")

# 1. Dynamically read classes from training directory
def get_class_names():
    train_path = r"D:\Major\Marine_Project\dataset\train"
    if os.path.exists(train_path):
        classes = sorted([d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))])
        return classes
    return []

CLASS_NAMES = get_class_names()

def predict_efficientnet(image):
    if not CLASS_NAMES:
        return "Error: Raw dataset empty. Cannot map predictions."
        
    weights_path = r"D:\Major\Marine_Project\weights\efficientnet_b0.pth"
    if not os.path.exists(weights_path):
        return "Error: EfficientNet weights not found. Please train the model first."
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(CLASS_NAMES)
    
    model = models.efficientnet_b0()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    # Model evaluates incoming user photos natively at 666x666 bounds
    transform = transforms.Compose([
        transforms.Resize((666, 666)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    img_t = transform(image)
    batch_t = torch.unsqueeze(img_t, 0).to(device)
    
    with torch.no_grad():
        out = model(batch_t)
        prob = torch.nn.functional.softmax(out, dim=1)[0] * 100
        _, index = torch.max(out, 1)
        
    confidence = prob[index[0]].item()
    return f"**{CLASS_NAMES[index[0]].replace('_', ' ').capitalize()}** ({confidence:.2f}% confidence)"

def predict_yolo(image):
    weights_path = r"D:\Major\Marine_Project\runs\yolo_classification\weights\best.pt"
    if not os.path.exists(weights_path):
        return "Error: YOLO weights not found. Please train the model first."
        
    model = YOLO(weights_path)
    # Perform prediction safely
    results = model(image)
    
    if hasattr(results[0], 'probs') and results[0].probs is not None:
        probs = results[0].probs
        top1_index = probs.top1
        confidence = probs.top1conf.item() * 100
        class_name = results[0].names[top1_index] 
        return f"**{class_name.replace('_', ' ').capitalize()}** ({confidence:.2f}% confidence)"
    else:
        return "Prediction failed to decode."

model_choice = st.sidebar.selectbox("Choose AI Engine", ("EfficientNet", "YOLO Classification"))

if not CLASS_NAMES:
    st.warning("Warning: Could not dynamically load the 23-Classes. Did you run prepare_data.py?")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    
    st.write("### Analysis Results")
    with st.spinner("Analyzing image..."):
        try:
            if "EfficientNet" in model_choice:
                result = predict_efficientnet(img)
            else:
                result = predict_yolo(img)

            if "Error" in result:
                st.error(result)
            else:
                st.success(f"Predicted Class: {result}")
        except Exception as e:
            st.error(f"An error occurred: {e}")
