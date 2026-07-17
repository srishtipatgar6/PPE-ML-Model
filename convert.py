import pandas as pd
import os

csv_path = r"D:\cam1\archive\train\train\_annotations.csv"
img_folder = r"D:\cam1\archive\train\train"
label_folder = r"D:\cam1\archive\train\labels"

os.makedirs(label_folder, exist_ok=True)

df = pd.read_csv(csv_path)

class_map = {
    "Safety Vest": 0,
    "NO-Safety Vest": 1
}

for _, row in df.iterrows():
    img_w = row["width"]
    img_h = row["height"]

    cls = class_map[row["class"]]

    xmin, ymin, xmax, ymax = row["xmin"], row["ymin"], row["xmax"], row["ymax"]

    x_center = (xmin + xmax) / 2 / img_w
    y_center = (ymin + ymax) / 2 / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h

    filename = row["filename"].replace(".jpg", ".txt")
    txt_path = os.path.join(label_folder, filename)

    with open(txt_path, "a") as f:
        f.write(f"{cls} {x_center} {y_center} {w} {h}\n")

print("Conversion done")