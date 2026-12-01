"""Fine-tunes a COCO-pretrained YOLO11 detector on the AnimalTrack training videos (one class, "animal") and exports it
to ONNX for SwisTrack's ObjectDetectionDNN component.

Usage: python train_detector.py WORK_DIR [--model yolo11s.pt] [--epochs 30] [--device mps]    (requires ultralytics)
Writes WORK_DIR/detector.onnx (and the PyTorch weights WORK_DIR/detector.pt, used by the ByteTrack and BoT-SORT baselines).
"""
import argparse, os, shutil
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("work")
parser.add_argument("--model", default="yolo11s.pt")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--device", default="mps")
args = parser.parse_args()

work = os.path.abspath(args.work)
model = YOLO(args.model)
model.train(data=os.path.join(work, "yolo", "animaltrack.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, project=os.path.join(work, "runs"), name="detector", exist_ok=True, seed=0, plots=False, workers=4)
best = os.path.join(work, "runs", "detector", "weights", "best.pt")
shutil.copy(best, os.path.join(work, "detector.pt"))
onnx = YOLO(best).export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False)
shutil.copy(onnx, os.path.join(work, "detector.onnx"))
print("wrote", os.path.join(work, "detector.onnx"))
