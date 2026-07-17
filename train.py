from ultralytics import YOLO
import torch

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Training on: {device}")

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")   # You can also use yolo11n.pt if it's available in your installed version

# Train
results = model.train(
    data=r"D:\cam1\archive\data.yaml",
    epochs=10,
    imgsz=416,          # Smaller image size for faster CPU training
    batch=4,            # Lower batch size to reduce memory usage
    workers=0,          # Recommended on Windows
    device=device,
    project="runs",
    name="safety_vest_detection",
    pretrained=True,
    cache=False,
    verbose=True
)

print("Training Complete!")