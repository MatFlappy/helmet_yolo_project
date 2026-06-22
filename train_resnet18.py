import os
import pandas as pd
from PIL import Image

import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


class HelmetDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.folder = folder
        self.data = pd.read_csv(os.path.join(folder, "_classes.csv"))
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.folder, row["filename"].strip())
        image = Image.open(img_path).convert("RGB")

        label = 0 if row[" head"] == 1 else 1

        if self.transform:
            image = self.transform(image)

        return image, label


train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

valid_tf = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor()
])

train_ds = HelmetDataset("dataset/train", train_tf)
valid_ds = HelmetDataset("dataset/valid", valid_tf)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
valid_loader = DataLoader(valid_ds, batch_size=8)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = models.densenet121(
    weights=models.DenseNet121_Weights.DEFAULT
)

model.classifier = nn.Linear(
    model.classifier.in_features,
    2
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

best_acc = 0

for epoch in range(5):
    model.train()
    train_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total
    print(f"Epoch {epoch+1}/5 | Loss: {train_loss:.4f} | Valid Accuracy: {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "densenet121_helmet_best.pth")

print("Best accuracy:", best_acc)