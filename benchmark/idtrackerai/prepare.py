"""Prepares videos of the idtracker.ai benchmark (Torrents et al., eLife 2025; 33 videos of zebrafish, flies and mice
with human-validated identities) for SwisTrack: a clean clip of the first part of each video, a background image, the
arena mask, the ground truth and idtracker.ai's own output (version 5) for the same frames.

Usage: python prepare.py DATA_DIR WORK_DIR [--frames N] [--segment] [drosophila_10 ...]    (requires numpy, opencv-python, ffmpeg)

DATA_DIR/NAME/ holds what fetch.py downloads: video_head.avi (the first part of the video), validated.npy (ground
truth), idtrackerai_v5.npy and idtrackerai_v5_interpolated.npy (idtracker.ai's output without and with positions
during crossings) and session.json (with idtracker.ai's segmentation parameters, which SwisTrack reuses). With --segment,
the clip is made from the later segment that fetch_segment.py downloads (video_segment.avi) instead of the first part.
"""
import ast, json, os, subprocess, sys
import cv2
import numpy as np

arguments = sys.argv[1:]
max_frames = 3600
segment = "--segment" in arguments
if segment:
    arguments.remove("--segment")
if "--frames" in arguments:
    k = arguments.index("--frames")
    max_frames = int(arguments[k + 1])
    del arguments[k:k + 2]
data, work = arguments[0], arguments[1]
names = arguments[2:] or sorted(n for n in os.listdir(data) if os.path.exists(os.path.join(data, n, "validated.npy")))


def roi_mask(rois, shape):
    if not rois:
        return np.full(shape, 255, np.uint8)
    mask = np.zeros(shape, np.uint8)
    for roi in rois:
        sign, kind, rest = roi[0], roi[2:].split(" ", 1)[0], roi[2:].split(" ", 1)[1]
        value = 255 if sign == "+" else 0
        if kind == "Ellipse":
            e = ast.literal_eval(rest)
            cv2.ellipse(mask, tuple(e["center"]), tuple(e["axes"]), e["angle"], 0, 360, value, -1)
        elif kind == "Polygon":
            cv2.fillPoly(mask, [np.array(ast.literal_eval(rest), np.int32)], value)
        elif kind == "Rectangle":
            r = ast.literal_eval(rest)
            cv2.rectangle(mask, tuple(r[0]), tuple(r[1]), value, -1)
        else:
            raise ValueError("unknown ROI " + roi)
    return mask


def write_trajectories(path, trajectories, frames):
    with open(path, "w") as f:
        f.write("frame,id,x,y\n")
        for frame in range(frames):
            for animal, (x, y) in enumerate(trajectories[frame]):
                if np.isfinite(x):
                    f.write(f"{frame},{animal + 1},{x:.2f},{y:.2f}\n")


for name in names:
    src, dst = os.path.join(data, name), os.path.join(work, name)
    head = os.path.join(src, "video_segment.avi" if segment else "video_head.avi")
    if not os.path.exists(head) or os.path.getsize(head) < 10_000_000:
        print(name, "skipped: video not downloaded", flush=True)
        continue
    start = json.load(open(os.path.join(src, "video_segment.json")))["start"] if segment else 0	# first frame of the clip in the video
    os.makedirs(dst, exist_ok=True)
    video = os.path.join(dst, "video.avi")
    if not os.path.exists(video):  # rewrites the truncated download as a clean file with an index
        subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-err_detect", "ignore_err", "-i", head, "-frames:v", str(max_frames),
                        "-c", "copy", video], check=False)
    capture = cv2.VideoCapture(video)
    frames, sample = 0, []
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, count // 60)
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if frames % step == 0:
            sample.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        frames += 1
    frames -= 1  # the last frame of a truncated download may be incomplete
    params = json.load(open(os.path.join(src, "session.json")))	# the parameters idtracker.ai used
    session = params
    shape = sample[0].shape
    low, high = params["intensity_ths"]
    animals = int(params["number_of_animals"])
    mask = roi_mask(params.get("roi_list") or [], shape)
    cv2.imwrite(os.path.join(dst, "mask.png"), mask)
    median = np.median(np.stack(sample), axis=0).astype(np.uint8)
    white = np.full(shape, 255, np.uint8)
    # idtracker.ai's thresholds have meant different things in its versions: a minimum difference to the background
    # (idtracker.ai 5 and 6, [low, 255]), or a range of raw intensities (dark animals, [0, high]). Each candidate is
    # checked on sampled frames; the one whose number of blobs is closest to the number of animals is used.
    candidates = []
    if params.get("use_bkg"):
        candidates += [("AbsDiff", low, median), ("AbsDiff", high, median)]
    candidates.append(("SubBackgroundImage", 255 - high, white))	# pixels darker than high: 255 - I > 255 - high
    # Our clips are short, so a median background can contain animals that rest; dark animals on a bright arena can
    # also be separated by an intensity threshold (Otsu's, inside the arena)
    otsu, _ = cv2.threshold(sample[0][mask > 0].reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(("SubBackgroundImage", int(255 - otsu), white))
    best = None
    for mode, threshold, background in candidates:
        counts = []
        for image in sample[:: max(1, len(sample) // 10)]:
            difference = cv2.absdiff(image, background) if mode == "AbsDiff" else cv2.subtract(background, image)
            binary = ((difference > threshold) & (mask > 0)).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(binary)
            counts.append(int((stats[1:, cv2.CC_STAT_AREA] >= params["area_ths"][0]).sum()))
        error = abs(float(np.median(counts)) - animals)
        if best is None or error < best[0]:
            best = (error, mode, threshold, background, counts)
    _, mode, threshold, background, counts = best
    cv2.imwrite(os.path.join(dst, "background.png"), background)
    truth = np.load(os.path.join(src, "validated.npy"), allow_pickle=True).item()
    write_trajectories(os.path.join(dst, "gt.csv"), truth["trajectories"][start:], frames)
    for version in ("idtrackerai_v5", "idtrackerai_v5_interpolated"):
        path = os.path.join(src, version + ".npy")
        if os.path.exists(path):
            write_trajectories(os.path.join(dst, version + ".csv"), np.load(path, allow_pickle=True).item()["trajectories"][start:], frames)
    info = {"name": name, "animals": int(session["number_of_animals"]), "frames": frames, "fps": session["frames_per_second"],
            "bodyLength": float(session["median_body_length"]), "mode": mode, "threshold": int(threshold),
            "minArea": int(params["area_ths"][0]), "width": shape[1], "height": shape[0], "start": start}
    json.dump(info, open(os.path.join(dst, "info.json"), "w"), indent=1)
    print(name, f"{frames} frames, {info['animals']} animals, body length {info['bodyLength']:.0f} px, blobs per frame {counts}", flush=True)
