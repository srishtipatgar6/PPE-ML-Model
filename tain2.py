from ultralytics import YOLO
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

model = YOLO("yolov8n.pt")

results = model.train(
    data=r"D:\cam1\archive\data.yaml",
    epochs=30,
    imgsz=416,
    batch=8,
    workers=0,
    device=device,
    cache=True,
    pretrained=True,
    patience=10
)