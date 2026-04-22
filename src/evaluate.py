import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from ultralytics import YOLO

def evaluate_models():
    data_dir = r"D:\Major\Marine_Project\dataset"
    test_dir = os.path.join(data_dir, "test")
    
    print("Evaluating Models on the 30% Test Set...")
    
    # 1. Evaluate YOLOv10 (classification)
    yolo_model_path = r"D:\Major\Marine_Project\runs\yolo_classification\weights\best.pt"
    if os.path.exists(yolo_model_path):
        print("\n--- YOLO Evaluation ---")
        model_yolo = YOLO(yolo_model_path)
        # YOLO validate on the test set
        # Since YOLO automatically looks for 'val' when passing split='test' (if defined in yaml), 
        # in classification it actually assumes a folder path.
        metrics_yolo = model_yolo.val(data=data_dir, split='test')
        print(f"YOLO Top-1 Accuracy: {metrics_yolo.top1}")
    else:
        print("\nYOLO model not found. Please train it first.")

    # 2. Evaluate EfficientNet
    eff_model_path = r"D:\Major\Marine_Project\weights\efficientnet_b0.pth"
    if os.path.exists(eff_model_path):
        print("\n--- EfficientNet Evaluation ---")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load dataset
        test_transforms = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        test_dataset = datasets.ImageFolder(test_dir, test_transforms)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        class_names = test_dataset.classes
        num_classes = len(class_names)
        
        # Load model
        model_eff = models.efficientnet_b0()
        model_eff.classifier[1] = torch.nn.Linear(model_eff.classifier[1].in_features, num_classes)
        model_eff.load_state_dict(torch.load(eff_model_path, map_location=device))
        model_eff = model_eff.to(device)
        model_eff.eval()
        
        all_preds = []
        all_labels = []
        
        print("Running inference...")
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model_eff(inputs)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        # Generate Classification Report
        print("\nEfficientNet Classification Report:")
        print(classification_report(all_labels, all_preds, target_names=class_names))
        
        # Plot Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title('EfficientNet Confusion Matrix')
        plt.ylabel('True Class')
        plt.xlabel('Predicted Class')
        os.makedirs(r"D:\Major\Marine_Project\results", exist_ok=True)
        cm_path = r"D:\Major\Marine_Project\results\effnet_confusion_matrix.png"
        plt.savefig(cm_path)
        print(f"Saved Confusion Matrix to {cm_path}")
        
    else:
        print("\nEfficientNet model not found. Please train it first.")

if __name__ == "__main__":
    evaluate_models()
