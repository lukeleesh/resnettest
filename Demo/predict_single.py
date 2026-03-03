import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F

# -----------------------------
# 1. Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 2. Load trained model
# -----------------------------
num_classes = 2
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load("resnet_cat_dog.pth", map_location=device))
model = model.to(device)
model.eval()

# -----------------------------
# 3. Image transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# 4. Load your image
# -----------------------------
img_path = "test_image.jpg"  # replace with your image path
image = Image.open(img_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)  # add batch dimension

# -----------------------------
# 5. Predict with probabilities
# -----------------------------
with torch.no_grad():
    outputs = model(image)
    probs = F.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probs, 1)

classes = ["cat", "dog"]
pred_class = classes[predicted.item()]
pred_conf = confidence.item() * 100

# -----------------------------
# 6. Print results
# -----------------------------
print(f"Prediction: {pred_class} ({pred_conf:.2f}% confidence)")
print("Probabilities:")
for i, cls in enumerate(classes):
    print(f"  {cls}: {probs[0][i].item()*100:.2f}%")
