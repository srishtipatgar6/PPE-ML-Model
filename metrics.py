from ultralytics import YOLO

model = YOLO(r"runs\detect\runs\safety_vest_detection-3\weights\best.pt")

metrics = model.val()

print(metrics)