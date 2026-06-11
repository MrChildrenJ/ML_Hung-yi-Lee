import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# Set random seeds for reproducibility
random.seed(531)
np.random.seed(531)
torch.manual_seed(531)
torch.cuda.manual_seed_all(531)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Load class names from train.json
train_data_path = "/content/hw2_data/train.json"
with open(train_data_path, 'r') as f:
    train_data = json.load(f)
class_names = sorted(set(item['label'] for item in train_data))
num_classes = len(class_names)

# Define transformations
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Dataset class
class IdolDataset(Dataset):
    def __init__(self, data, data_dir, transform=None, has_labels=True):
        self.data = data
        self.data_dir = data_dir
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = os.path.join(self.data_dir, item['filename'])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        if self.has_labels:
            label = class_names.index(item['label'])
            return image, label
        else:
            return image, item['id']

# Load datasets
train_dataset = IdolDataset(train_data, "/content/hw2_data/train/", transform=transform)
val_data_path = "/content/hw2_data/val.json"
with open(val_data_path, 'r') as f:
    val_data = json.load(f)
val_dataset = IdolDataset(val_data, "/content/hw2_data/val/", transform=transform)

# Dataloaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)  # Reduced batch size to 32
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)  # Reduced batch size to 32

# Model definition
model = models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(512, num_classes)
model = model.to('cuda')

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training loop
start_time = time.time()
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to('cuda'), labels.to('cuda')
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to('cuda'), labels.to('cuda')
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_accuracy = correct / total
    print(f'Epoch {epoch+1}, Training Loss: {running_loss/len(train_loader):.4f}, Validation Accuracy: {val_accuracy:.4f}')
    
    if time.time() - start_time > 240:
        break

# Final validation accuracy
print(f'Validation Accuracy: {val_accuracy:.4f}')

# Test predictions
test_data_path = "/content/hw2_data/test.json"
with open(test_data_path, 'r') as f:
    test_data = json.load(f)
test_dataset = IdolDataset(test_data, "/content/hw2_data/test/", transform=transform, has_labels=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)  # Reduced batch size to 32

model.eval()
predictions = []
with torch.no_grad():
    for images, ids in test_loader:
        images = images.to('cuda')
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        for i in range(len(ids)):
            predictions.append({"id": ids[i].item(), "pred": class_names[predicted[i].item()]})

# Ensure the directory exists
os.makedirs("/kaggle/working/", exist_ok=True)

# Save predictions to JSON
with open("/kaggle/working/pred.json", 'w') as f:
    json.dump(predictions, f, indent=4)