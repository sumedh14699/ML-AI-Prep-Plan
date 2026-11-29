# Vision with YOLO

```powershell
..\..\apps\server\.venv\Scripts\python.exe -m pip install ultralytics
..\..\apps\server\.venv\Scripts\python.exe detect.py path\to\image.jpg
..\..\apps\server\.venv\Scripts\python.exe detect.py webcam
```

## Train your own detector

1. Collect 100–300 images per class in realistic conditions. Keep each capture session together (for splitting).
2. Label boxes with Label Studio or CVAT and export in **YOLO format**.
3. Create `data.yaml`:

   ```yaml
   path: ./dataset
   train: images/train
   val: images/val
   names: {0: ripe_tomato, 1: unripe_tomato}
   ```

4. Train: `yolo detect train data=data.yaml model=yolov8n.pt epochs=50 imgsz=640`
5. Evaluate on a held-out session; inspect every false positive/negative.
6. Export for the edge: `yolo export model=runs/detect/train/weights/best.pt format=onnx` (or `tflite`, `ncnn` for Raspberry Pi).
