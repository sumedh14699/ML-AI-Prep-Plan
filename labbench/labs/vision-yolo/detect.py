"""Run a pretrained YOLO detector on an image or the webcam.

Usage:  python detect.py image.jpg      -> prints detections, saves image_detected.jpg
        python detect.py webcam         -> live window (press q to quit)
"""
import sys
from pathlib import Path

from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # downloads ~6 MB on first use

if len(sys.argv) < 2:
    sys.exit(__doc__)
src = sys.argv[1]
if src == "webcam":
    for _ in model(source=0, show=True, stream=True, verbose=False):
        pass
else:
    res = model(src, verbose=False)[0]
    for box in res.boxes:
        name = res.names[int(box.cls)]
        x1, y1, x2, y2 = [round(v) for v in box.xyxy[0].tolist()]
        print(f"{name:12s} {float(box.conf):.2f}  ({x1},{y1})-({x2},{y2})")
    out = Path(src).with_name(Path(src).stem + "_detected.jpg")
    res.save(filename=str(out))
    print("saved", out)
