"""Runs SwisTrack (the fine-tuned YOLO detector + MultiObjectTracking) on prepared AnimalTrack videos, and, with the same
detector, the ByteTrack and BoT-SORT trackers of Ultralytics; scores all of them with HOTA, MOTA and IDF1 (boxes,
IoU >= 0.5), per video and combined over all videos.

Usage: python run.py BUILD_DIR WORK_DIR [--part test|val] [--baselines] [--tracker KEY=VALUE ...]
       (requires numpy; --baselines requires ultralytics)
"""
import argparse, json, os, subprocess, time

parser = argparse.ArgumentParser()
parser.add_argument("build")
parser.add_argument("work")
parser.add_argument("--part", default="test")
parser.add_argument("--baselines", action="store_true")
parser.add_argument("--tracker", nargs="*", default=[], help="MultiObjectTracking parameters, e.g. MaxDistance=150")
parser.add_argument("--tag", default="swistrack")
args = parser.parse_args()
build, work = os.path.abspath(args.build), os.path.abspath(args.work)
part = os.path.join(work, args.part)
names = sorted(n for n in os.listdir(part) if os.path.exists(os.path.join(part, n, "gt.csv")))

# Tuned on the 4 training videos held out by prepare.py (run.py --part val --tracker ...)
TRACKER = {"MaxDistance": "100", "UseMahalanobis": "false", "MinHits": "3", "MaxAge": "30", "SizeWeight": "0.5",
           "HighScoreThreshold": "0.6", "LowScoreThreshold": "0.1", "NewTrackScoreThreshold": "0.6", "MeasurementNoise": "20",
           "ProcessNoise": "2"}
TRACKER.update(dict(p.split("=", 1) for p in args.tracker))


def run_swistrack(folder):
    run = os.path.join(folder, args.tag)
    os.makedirs(run, exist_ok=True)
    tracker = "".join(f'<parameter name="{k}" value="{v}"/>' for k, v in TRACKER.items())
    components = [
        '<component type="InputFileAVI"><parameter name="File" value="../video.mp4"/></component>',
        '<component type="ConvertInputToColor"/>',
        f'<component type="ObjectDetectionDNN"><parameter name="ModelFile" value="{os.path.join(work, "detector.onnx")}"/>'
        '<parameter name="Format" value="yolov8"/><parameter name="MinScore" value="0.1"/><parameter name="NMSThreshold" value="0.7"/></component>',
        f'<component type="MultiObjectTracking">{tracker}</component>',
        '<component type="OutputParticlesToFile"/>']
    xml = '<?xml version="1.0" encoding="utf-8"?>\n<swistrack><components>\n' + "\n".join(components) + "\n</components></swistrack>\n"
    open(os.path.join(run, "run.swistrack"), "w").write(xml)
    start = time.time()
    subprocess.run([os.path.join(build, "SwisTrack-batch"), "run.swistrack"], cwd=run, env=dict(os.environ, SWISTRACK_HOME=build),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    seconds = time.time() - start
    # Tracked detections (particles that the tracker assigned to a track) with their boxes
    out = os.path.join(run, "tracks_boxes.csv")
    with open(os.path.join(run, "testing", "particles.csv")) as f, open(out, "w") as o:
        header = [h.strip("% ") for h in f.readline().rstrip("\n").split("\t")]
        c = {h: i for i, h in enumerate(header)}
        o.write("frame,id,x,y,w,h\n")
        frames = set()
        for line in f:
            r = line.rstrip("\n").split("\t")
            frames.add(r[c["Frame number"]])
            if int(r[c["ID"]]) >= 0 and float(r[c["Box width"]]) > 0:
                o.write(f"{r[c['Frame number']]},{r[c['ID']]},{r[c['Box left']]},{r[c['Box top']]},{r[c['Box width']]},{r[c['Box height']]}\n")
    return out, seconds


def run_ultralytics(folder, tracker):
    from ultralytics import YOLO
    model = YOLO(os.path.join(work, "detector.pt"))
    out = os.path.join(folder, tracker.replace(".yaml", ".csv"))
    start = time.time()
    with open(out, "w") as o:
        o.write("frame,id,x,y,w,h\n")
        for frame, result in enumerate(model.track(os.path.join(folder, "video.mp4"), tracker=tracker, conf=0.1, iou=0.7,
                                                   stream=True, verbose=False, persist=True)):
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue
            for (x0, y0, x1, y1), i in zip(boxes.xyxy.tolist(), boxes.id.int().tolist()):
                o.write(f"{frame},{i},{x0:.1f},{y0:.1f},{x1 - x0:.1f},{y1 - y0:.1f}\n")
    return out, time.time() - start


def evaluate(gt, hypothesis):
    out = subprocess.run([os.path.join(build, "swistrack-eval"), gt, hypothesis, "--iou", "0.5", "--json"], capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def combine(files, output):  # all videos as one sequence: frames and IDs offset per video
    with open(output, "w") as o:
        o.write("frame,id,x,y,w,h\n")
        for k, path in enumerate(files):
            with open(path) as f:
                f.readline()
                for line in f:
                    frame, i, rest = line.split(",", 2)
                    o.write(f"{int(frame) + 100000 * k},{int(i) + 100000 * k},{rest}")
    return output


methods = {"SwisTrack": lambda folder: run_swistrack(folder)}
if args.baselines:
    methods["ByteTrack (Ultralytics)"] = lambda folder: run_ultralytics(folder, "bytetrack.yaml")
    methods["BoT-SORT (Ultralytics)"] = lambda folder: run_ultralytics(folder, "botsort.yaml")
results, outputs, frames = {}, {m: [] for m in methods}, 0
for name in names:
    folder = os.path.join(part, name)
    results[name] = {}
    for method, run in methods.items():
        hypothesis, seconds = run(folder)
        outputs[method].append(hypothesis)
        m = results[name][method] = evaluate(os.path.join(folder, "gt.csv"), hypothesis)
        m["seconds"] = seconds
        print(f"{name:12s} {method:25s} HOTA {m['HOTA']:.3f}  MOTA {m['MOTA']:.3f}  IDF1 {m['IDF1']:.3f}  ID switches {m['IDSW']:5d}  {seconds:.0f} s", flush=True)
gt = combine([os.path.join(part, n, "gt.csv") for n in names], os.path.join(part, "gt_combined.csv"))
results["combined"] = {}
for method in methods:
    m = results["combined"][method] = evaluate(gt, combine(outputs[method], os.path.join(part, f"combined_{method.split()[0]}.csv")))
    print(f"{'combined':12s} {method:25s} HOTA {m['HOTA']:.3f}  MOTA {m['MOTA']:.3f}  IDF1 {m['IDF1']:.3f}  ID switches {m['IDSW']:5d}", flush=True)
results["tracker parameters"] = TRACKER
json.dump(results, open(os.path.join(work, f"results_{args.part}_{args.tag}.json"), "w"), indent=1)
