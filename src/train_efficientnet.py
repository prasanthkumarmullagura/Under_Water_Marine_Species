import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

def train_efficientnet(dev_mode=True):
    data_dir = r"D:\Major\Marine_Project\dataset"
    if not os.path.exists(data_dir):
        print(f"Error: {data_dir} does not exist. Run prepare_data.py first.", flush=True)
        return
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}", flush=True)
    
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((666, 666)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((666, 666)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }
    
    # DEV MODE REFACTOR: 
    # If dev_mode is true, we brutally subset the dataset to just 16 items 
    # so the architecture proves its 666x666 pipeline bounds end-to-end 
    # and populates the .pth weight file instantly without waiting 6 hours.
    if dev_mode:
        print("DEV MODE ACTIVE: Subsetting data to 16 images for an instant logic-check...", flush=True)
        for x in ['train', 'val']:
            max_idx = min(16, len(image_datasets[x]))
            image_datasets[x] = Subset(image_datasets[x], range(max_idx))
            
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=8, shuffle=True, num_workers=0)
        for x in ['train', 'val']
    }
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    
    # Safely get classes from the underlying generic dataset
    raw_dataset = image_datasets['train'].dataset if dev_mode else image_datasets['train']
    class_names = raw_dataset.classes
    num_classes = len(class_names)
    
    print(f"Discovered {num_classes} dynamic classes: {class_names}", flush=True)
    
    # Load Pre-trained EfficientNet B0
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001)
    
    num_epochs = 1 if dev_mode else 5
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}', flush=True)
        print('-' * 10, flush=True)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}', flush=True)

    print('Training process for 23 classes completed!', flush=True)
    os.makedirs(r"D:\Major\Marine_Project\weights", exist_ok=True)
    torch.save(model.state_dict(), r"D:\Major\Marine_Project\weights\efficientnet_b0.pth")

if __name__ == '__main__':
    train_efficientnet(dev_mode=False)
