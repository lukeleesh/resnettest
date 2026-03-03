# train_resnet.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# -----------------------------
# 1. Device configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------
# 2. Hyperparameters
# -----------------------------
num_epochs = 5
batch_size = 16
learning_rate = 1e-4
num_classes = 2  # Cat vs Dog

# -----------------------------
# 3. Data transforms & loaders
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder("dataset/train", transform=transform)
val_dataset = datasets.ImageFolder("dataset/val", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# -----------------------------
# 4. Model (ResNet-50 pretrained on ImageNet)
# -----------------------------
weights = models.ResNet50_Weights.IMAGENET1K_V1
model = models.resnet50(weights=weights)

model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# -----------------------------
# 5. Loss & optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# -----------------------------
# 6. Training loop with progress bar
# -----------------------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}]")
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

        loop.set_postfix(loss=running_loss / total_train,
                         acc=100 * correct_train / total_train)

    train_acc = 100 * correct_train / total_train
    print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {running_loss / len(train_loader):.4f}, Train Acc: {train_acc:.2f}%")

    # -----------------------------
    # 7. Validation
    # -----------------------------
    model.eval()
    correct_val = 0
    total_val = 0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    val_acc = 100 * correct_val / total_val
    print(f"Validation Loss: {val_loss / len(val_loader):.4f}, Validation Acc: {val_acc:.2f}%\n")

# -----------------------------
# 8. Save the model
# -----------------------------
torch.save(model.state_dict(), "resnet50_cat_dog.pth")
print("Model saved as resnet50_cat_dog.pth")
# train_resnet.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# -----------------------------
# 1. Device configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------
# 2. Hyperparameters
# -----------------------------
num_epochs = 5
batch_size = 16
learning_rate = 1e-4
num_classes = 2  # Cat vs Dog

# -----------------------------
# 3. Data transforms & loaders
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder("dataset/train", transform=transform)
val_dataset = datasets.ImageFolder("dataset/val", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# -----------------------------
# 4. Model (ResNet-50 pretrained on ImageNet)
# -----------------------------
weights = models.ResNet50_Weights.IMAGENET1K_V1
model = models.resnet50(weights=weights)

model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# -----------------------------
# 5. Loss & optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# -----------------------------
# 6. Training loop with progress bar
# -----------------------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}]")
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

        loop.set_postfix(loss=running_loss / total_train,
                         acc=100 * correct_train / total_train)

    train_acc = 100 * correct_train / total_train
    print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {running_loss / len(train_loader):.4f}, Train Acc: {train_acc:.2f}%")

    # -----------------------------
    # 7. Validation
    # -----------------------------
    model.eval()
    correct_val = 0
    total_val = 0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    val_acc = 100 * correct_val / total_val
    print(f"Validation Loss: {val_loss / len(val_loader):.4f}, Validation Acc: {val_acc:.2f}%\n")

# -----------------------------
# 8. Save the model
# -----------------------------
torch.save(model.state_dict(), "resnet50_cat_dog.pth")
print("Model saved as resnet50_cat_dog.pth")