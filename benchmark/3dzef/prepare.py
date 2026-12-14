"""Prepares downloaded 3D-ZeF sequences for SwisTrack: half-resolution videos of both views, median background
images, ground truth (top view in half-resolution pixels at the bounding box center, and 3D in cm), and camera
calibration files for swistrack-3d.

Usage: python prepare.py DATA_DIR WORK_DIR [ZebraFish-01 ...]    (requires numpy, opencv-python, ffmpeg)
"""
import csv, glob, json, os, re, subprocess, sys
import cv2
import numpy as np

data, work = sys.argv[1], sys.argv[2]
sequences = sys.argv[3:] or ["ZebraFish-01", "ZebraFish-02", "ZebraFish-03", "ZebraFish-04"]
W, H, SCALE = 1352, 760, 0.5


def load_json(path):  # the 3D-ZeF calibration files contain /* comments */
    return json.loads(re.sub(r"/\*.*?\*/", "", open(path).read(), flags=re.S))


for seq in sequences:
    src = os.path.join(data, "3DZeF20", "train", seq)
    dst = os.path.join(work, seq)
    for view, folder in (("T", dst), ("F", os.path.join(dst, "front"))):
        os.makedirs(folder, exist_ok=True)
        frames = sorted(glob.glob(os.path.join(src, f"img{view}", "*.jpg")))
        video = os.path.join(folder, "video.avi")
        if not os.path.exists(video):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "60", "-i", os.path.join(src, f"img{view}", "%06d.jpg"),
                            "-vf", f"scale={W}:{H}", "-c:v", "mjpeg", "-q:v", "2", video], check=True)
        sample = [cv2.resize(cv2.imread(f, cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_AREA) for f in frames[:: max(1, len(frames) // 80)]]
        cv2.imwrite(os.path.join(folder, "background.png"), np.median(np.stack(sample), axis=0).astype(np.uint8))

        intrinsic = load_json(os.path.join(src, f"cam{view}_intrinsic.json"))
        references = load_json(os.path.join(src, f"cam{view}_references.json"))
        calibration = {
            "K": intrinsic["K"], "distortion": np.array(intrinsic["Distortion"]).ravel().tolist(), "imageScale": SCALE,
            "references": [{"world": [r["world"]["x"], r["world"]["y"], r["world"]["z"]], "image": [r["camera"]["x"], r["camera"]["y"]]} for r in references]}
        json.dump(calibration, open(os.path.join(dst, f"cam{view}.json"), "w"), indent=1)

    # Ground truth: frame (0-based), id, 3D head position (cm), top view bounding box
    with open(os.path.join(dst, "gt.csv"), "w") as top, open(os.path.join(dst, "gt3d.csv"), "w") as world:
        top.write("frame,id,x,y\n")
        world.write("frame,id,x,y,z\n")
        for r in csv.reader(open(os.path.join(src, "gt", "gt.txt"))):
            f, i = int(r[0]) - 1, int(r[1])
            left, top_, width, height = map(float, r[7:11])
            top.write(f"{f},{i},{(left + width / 2) * SCALE:.2f},{(top_ + height / 2) * SCALE:.2f}\n")
            world.write(f"{f},{i},{r[2]},{r[3]},{r[4]}\n")
    print(seq, "prepared", flush=True)
