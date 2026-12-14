"""Prepares AnimalTrack (Zhang et al., IJCV 2023; 58 videos of 10 species in the wild, 32 for training, 26 for testing)
for SwisTrack: a YOLO training set (one class, "animal") from the training videos, and the test videos with their
ground truth as CSV (frame from 0, id, x, y = top-left corner, w, h).

Usage: python prepare.py DATA_DIR WORK_DIR [--every N]    (requires numpy, opencv-python)

DATA_DIR holds the unpacked Whole_AnimalTrack.zip (videos_all/, gt_all/) and the splits (videos_train.txt,
videos_test.txt) from https://hengfan2010.github.io/projects/AnimalTrack/download.html.
"""
import csv, os, random, sys
import cv2

arguments = sys.argv[1:]
every = 3
if "--every" in arguments:
    k = arguments.index("--every")
    every = int(arguments[k + 1])
    del arguments[k:k + 2]
data, work = arguments[0], arguments[1]


def find(name):
    for root, _, files in os.walk(data):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(name)


def read_gt(name):  # AnimalTrack: frame (from 1), id, left, top, width, height, confidence, class, visibility
    boxes = {}
    for r in csv.reader(open(find(name + "_gt.txt"))):
        if len(r) < 6 or (len(r) > 6 and float(r[6]) == 0):
            continue
        boxes.setdefault(int(float(r[0])) - 1, []).append((int(float(r[1])), *map(float, r[2:6])))
    return boxes


split = {s: [line.strip().replace(".mp4", "") for line in open(find(f"videos_{s}.txt")) if line.strip()] for s in ("train", "test")}

# Detector training set: every N-th frame of the training videos; 4 training videos are held out for validation
random.seed(0)
validation = set(random.sample(split["train"], 4))
for name in split["train"]:
    part = "val" if name in validation else "train"
    os.makedirs(os.path.join(work, "yolo", "images", part), exist_ok=True)
    os.makedirs(os.path.join(work, "yolo", "labels", part), exist_ok=True)
    boxes = read_gt(name)
    capture = cv2.VideoCapture(find(name + ".mp4"))
    frame = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if frame % every == 0 and frame in boxes:
            h, w = image.shape[:2]
            stem = f"{name}_{frame:05d}"
            cv2.imwrite(os.path.join(work, "yolo", "images", part, stem + ".jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(work, "yolo", "labels", part, stem + ".txt"), "w") as f:
                for _, left, top, bw, bh in boxes[frame]:
                    x0, y0, x1, y1 = max(0, left), max(0, top), min(w, left + bw), min(h, top + bh)
                    if x1 > x0 and y1 > y0:
                        f.write(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
        frame += 1
    print("train" if part == "train" else "validation", name, frame, "frames", flush=True)
with open(os.path.join(work, "yolo", "animaltrack.yaml"), "w") as f:
    f.write(f"path: {os.path.abspath(os.path.join(work, 'yolo'))}\ntrain: images/train\nval: images/val\nnames:\n  0: animal\n")

# Test videos and the held-out training videos (for tuning the tracker), with ground truth
for part, name in [("test", n) for n in split["test"]] + [("val", n) for n in sorted(validation)]:
    folder = os.path.join(work, part, name)
    os.makedirs(folder, exist_ok=True)
    video = os.path.join(folder, "video.mp4")
    if not os.path.exists(video):
        os.symlink(os.path.abspath(find(name + ".mp4")), video)
    with open(os.path.join(folder, "gt.csv"), "w") as f:
        f.write("frame,id,x,y,w,h\n")
        for frame, rows in sorted(read_gt(name).items()):
            for i, left, top, bw, bh in rows:
                f.write(f"{frame},{i},{left:.1f},{top:.1f},{bw:.1f},{bh:.1f}\n")
    print(part, name, flush=True)
