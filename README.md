# 🌊 Under Water Marine Species Classification

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)

A professional-grade deep learning pipeline for classifying 23 distinct species of marine life. This project utilizes state-of-the-art architectures (**EfficientNet-B0** and **YOLOv10**) with a custom high-resolution preprocessing pipeline.

## 🚀 Key Features

- **23 Marine Species**: Robust classification for Clams, Corals, Dolphins, Octopus, Sharks, and more.
- **High-Res Geometry**: Custom preprocessing pipeline targeting **666x666 pixel** resolution for capturing fine underwater details.
- **Dual Engine Inference**: Support for both EfficientNet-B0 (PyTorch) and YOLOv10 (Ultralytics) classification engines.
- **Dynamic Streamlit UI**: User-friendly web interface for real-time image uploads and species identification.
- **Automated Data Pipeline**: Stratified 60/10/30 split logic with integrated rotational data augmentation.

## 📂 Project Structure

```text
Marine_Project/
├── src/
│   ├── prepare_data.py        # Data extraction, split, and 666x666 resizing
│   ├── train_efficientnet.py  # PyTorch EfficientNet-B0 training logic
│   ├── train_yolo.py          # Ultralytics YOLOv10 classification training
│   ├── evaluate.py            # Performance metrics and evaluation
│   └── app_streamlit.py       # Main web application interface
├── weights/
│   └── efficientnet_b0.pth    # Trained model weights
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/prasanthkumarmullagura/Under_Water_Marine_Species.git
   cd Under_Water_Marine_Species
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Data Preparation**:
   Place your raw images in the `data/` folder (organized by class subfolders) and run:
   ```bash
   python src/prepare_data.py
   ```

4. **Training**:
   ```bash
   python src/train_efficientnet.py
   ```

5. **Run the App**:
   ```bash
   streamlit run src/app_streamlit.py
   ```

## 📊 Model Performance

The model was trained using a custom 666x666 resize transformation and evaluated on a 30% held-out test set. Both EfficientNet and YOLO architectures are supported to provide a comparative analysis of classification accuracy.

## 🐙 Supported Species (23)

Clams, Corals, Crabs, Dolphin, Eel, Fish, Jelly Fish, Lobster, Nudibranchs, Octopus, Otter, Penguin, Puffers, Sea Rays, Sea Urchins, Seahorse, Seal, Sharks, Shrimp, Squid, Starfish, Turtle_Tortoise, Whale.

---
*Developed as a Major Project for Marine Life AI Research.*
