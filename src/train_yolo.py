from ultralytics import YOLO
import os

def train_yolo():
    data_dir = r"D:\Major\Marine_Project\dataset"
    print(f"Starting YOLO Training on {data_dir}...")
    
    try:
        model = YOLO("yolov10n.pt", task='classify')
    except Exception as e:
        model = YOLO("yolov8n-cls.pt")

    # Train model, explicitly defining imgsz=666
    results = model.train(
        data=data_dir,
        epochs=10, 
        imgsz=666, # Configured 666 geometry for YOLO
        batch=8, # Optimized batching to prevent OOM
        project=r"D:\Major\Marine_Project\runs",
        name="yolo_classification"
    )

    print("YOLO Training targeting 23 dynamic classes completed!")

if __name__ == "__main__":
    train_yolo()
