"""Runs SwisTrack on prepared 3D-ZeF sequences (top view only, with and without the size cue, and two-camera 3D)
and prints the identity metrics, scored in the top view.

Usage: python run.py BUILD_DIR WORK_DIR [ZebraFish-02 ...] [--identity-python PYTHON]    (requires numpy, opencv-python)
With --identity-python (a Python with torch, onnx and scipy), identity recovery is also scored with an identity network
trained by Code/tools/train_identity.py.
"""
import csv, json, os, subprocess, sys
import cv2
import numpy as np

arguments = sys.argv[1:]
identity_python = None
if "--identity-python" in arguments:
    k = arguments.index("--identity-python")
    identity_python = arguments[k + 1]
    del arguments[k:k + 2]
build, work = os.path.abspath(arguments[0]), os.path.abspath(arguments[1])
train_identity = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Code", "tools", "train_identity.py")
sequences = arguments[2:] or ["ZebraFish-01", "ZebraFish-02", "ZebraFish-03", "ZebraFish-04"]
FISH = {"ZebraFish-01": 2, "ZebraFish-02": 5, "ZebraFish-03": 2, "ZebraFish-04": 5}
THRESHOLD = 40  # px in the half-resolution top view (about half a fish length)


def run_swistrack(folder, name, components):
    run = os.path.join(folder, name)
    os.makedirs(run, exist_ok=True)
    xml = '<?xml version="1.0" encoding="utf-8"?>\n<swistrack><components>\n' + "\n".join(components) + "\n</components></swistrack>\n"
    open(os.path.join(run, "run.swistrack"), "w").write(xml)
    subprocess.run([os.path.join(build, "SwisTrack-batch"), "run.swistrack"], cwd=run, env=dict(os.environ, SWISTRACK_HOME=build),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return os.path.join(run, "testing")


def detection(threshold, min_area):
    return ['<component type="InputFileAVI"><parameter name="File" value="../video.avi"/></component>',
            '<component type="ConvertInputToGray"><parameter name="Channel" value="-1"/></component>',
            '<component type="BackgroundSubtractionGray"><parameter name="BackgroundImage" value="../background.png"/>'
            '<parameter name="Mode" value="SubBackgroundImage"/><parameter name="CorrectMean" value="false"/></component>',
            f'<component type="ThresholdGray"><parameter name="Threshold" value="{threshold}"/><parameter name="InvertThreshold" value="false"/></component>',
            f'<component type="BlobDetectionSplitting"><parameter name="MinArea" value="{min_area}"/><parameter name="MaxArea" value="0"/></component>']


def tracker_2d(fish, size_weight):
    return [f'<component type="MultiObjectTracking"><parameter name="MaxNumberOfTracks" value="{fish}"/>'
            f'<parameter name="FixedNumberOfObjects" value="true"/><parameter name="MaxDistance" value="70"/>'
            f'<parameter name="SizeWeight" value="{size_weight}"/></component>',
            '<component type="OutputTracksCSV"><parameter name="File" value="tracks.csv"/></component>',
            '<component type="OutputParticlesToFile"/>']  # track IDs and appearance, for swistrack-reid


def evaluate(gt, hypothesis):
    out = subprocess.run([os.path.join(build, "swistrack-eval"), gt, hypothesis, "--threshold", str(THRESHOLD), "--json"], capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def project_to_top(tracks3d, calibration_file, output):
    calibration = json.load(open(calibration_file))
    K, distortion = np.array(calibration["K"], float), np.array(calibration["distortion"], float)
    world = np.array([r["world"] for r in calibration["references"]], float)
    image = np.array([r["image"] for r in calibration["references"]], float)
    _, rvec, tvec = cv2.solvePnP(world, image, K, distortion, flags=cv2.SOLVEPNP_IPPE)
    rows = list(csv.DictReader(open(tracks3d)))
    with open(output, "w") as f:
        f.write("frame,id,x,y\n")
        if rows:
            points = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
            projected, _ = cv2.projectPoints(points, rvec, tvec, K, distortion)
            for r, p in zip(rows, projected.reshape(-1, 2) * calibration["imageScale"]):
                f.write(f"{r['frame']},{r['id']},{p[0]:.2f},{p[1]:.2f}\n")


results = {}
for seq in sequences:
    folder, fish = os.path.join(work, seq), FISH[seq]
    gt = os.path.join(folder, "gt.csv")
    r = results[seq] = {}
    for name, weight in (("top view", 0), ("top view + size cue", 0.5)):
        out = run_swistrack(folder, f"track_size{weight}", detection(40, 60) + tracker_2d(fish, weight))
        r[name] = evaluate(gt, os.path.join(out, "tracks.csv"))
        subprocess.run([os.path.join(build, "swistrack-reid"), os.path.join(out, "particles.csv"), os.path.join(out, "tracks.csv"),
                        "--out", os.path.join(out, "tracks_reid.csv")], check=True, stderr=subprocess.DEVNULL)
        r[name + " + identity recovery"] = evaluate(gt, os.path.join(out, "tracks_reid.csv"))
        if identity_python:
            subprocess.run([identity_python, train_identity, os.path.join(folder, "video.avi"), os.path.join(out, "particles.csv"),
                            os.path.join(out, "tracks.csv"), "--animals", str(fish), "--out", os.path.join(out, "identity.onnx"),
                            "--particles-out", os.path.join(out, "particles_identity.csv")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([os.path.join(build, "swistrack-reid"), os.path.join(out, "particles_identity.csv"), os.path.join(out, "tracks.csv"),
                            "--out", os.path.join(out, "tracks_reid_network.csv")], check=True, stderr=subprocess.DEVNULL)
            reliable = json.load(open(os.path.join(out, "identity.onnx.json")))["reliable"]
            r[name + " + identity network" + ("" if reliable else " (failed self-check)")] = evaluate(gt, os.path.join(out, "tracks_reid_network.csv"))
    if os.path.exists(os.path.join(folder, "front", "video.avi")):
        top = run_swistrack(folder, "detect", detection(40, 60) + ['<component type="OutputParticlesToFile"/>'])
        front = run_swistrack(os.path.join(folder, "front"), "detect", detection(25, 30) + ['<component type="OutputParticlesToFile"/>'])
        tracks3d = os.path.join(folder, "tracks3d.csv")
        subprocess.run([os.path.join(build, "swistrack-3d"), "--camera", os.path.join(folder, "camT.json"), os.path.join(top, "particles.csv"),
                        "--camera", os.path.join(folder, "camF.json"), os.path.join(front, "particles.csv"), "--out", tracks3d,
                        "--objects", str(fish), "--volume", "0", "0", "0", "29", "29", "15", "--max-ray-gap", "2",
                        "--measurement-noise", "2", "--process-noise", "0.05", "--max-distance", "5"], check=True, stdout=subprocess.DEVNULL)
        project_to_top(tracks3d, os.path.join(folder, "camT.json"), os.path.join(folder, "tracks3d_top.csv"))
        r["two cameras (3D)"] = evaluate(gt, os.path.join(folder, "tracks3d_top.csv"))
        r["two cameras (3D), scored in 3D at 3 cm"] = json.loads(subprocess.run(
            [os.path.join(build, "swistrack-eval"), os.path.join(folder, "gt3d.csv"), tracks3d, "--threshold", "3", "--json"],
            capture_output=True, text=True).stdout.strip().splitlines()[-1])
    for name, m in r.items():
        print(f"{seq} ({fish} fish)  {name:40s} IDF1 {m['IDF1']:.3f}  MOTA {m['MOTA']:.3f}  ID switches {m['IDSW']}", flush=True)
json.dump(results, open(os.path.join(work, "results.json"), "w"), indent=1)
