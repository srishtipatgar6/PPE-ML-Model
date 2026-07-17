from ultralytics import YOLO

model = YOLO(
    r"D:\cam1\archive\runs\detect\train-3\weights\best.pt"
)

results = model.predict(
    source=r"D:\cam1\archive\test2.jpg",   # change to your image
    conf=0.25,
    save=True,
    show=True
)

print("Prediction Complete!")

for result in results:
    for box in result.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        print(f"{model.names[cls]} : {conf:.2f}")