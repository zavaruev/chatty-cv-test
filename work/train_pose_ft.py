"""Fine-tune yolov8n-pose on the pose dev split and export ONNX (run on the GPU container)."""
from ultralytics import YOLO

m = YOLO("yolov8n-pose.pt")
m.train(data="/data_local/pose_yolo/dataset.yaml", epochs=60, imgsz=640, batch=16, device=0, workers=2,
        project="/w/work/pose_runs", name="ft", exist_ok=True,
        degrees=10.0, translate=0.1, scale=0.5, fliplr=0.5, mosaic=0.5, plots=False)
best = YOLO("/w/work/pose_runs/ft/weights/best.pt")
best.export(format="onnx", opset=17, imgsz=640, simplify=True, device="cpu")
