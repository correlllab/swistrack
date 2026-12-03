"""Runs SwisTrack on prepared videos of the idtracker.ai benchmark and scores it, and idtracker.ai's own output
(version 5, from the benchmark's tracked sessions) on the same frames, against the human-validated ground truth.

Usage: python run.py BUILD_DIR WORK_DIR [drosophila_10 ...] [--identity-python PYTHON]    (requires numpy, opencv-python)

Scoring follows Torrents et al. (2025): IDF1 with a match distance of one body length, all frames including crossings.
With --identity-python (a Python with torch, onnx, scipy and scikit-learn), identity recovery is also scored with an
identity network trained by Code/tools/train_identity.py, and with contrastive identity learning
(Code/tools/contrastive_identity.py).
"""
import json, os, subprocess, sys, time

arguments = sys.argv[1:]
identity_python = None
if "--identity-python" in arguments:
    k = arguments.index("--identity-python")
    identity_python = arguments[k + 1]
    del arguments[k:k + 2]
build, work = os.path.abspath(arguments[0]), os.path.abspath(arguments[1])
tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Code", "tools")
train_identity = os.path.join(tools, "train_identity.py")
contrastive_identity = os.path.join(tools, "contrastive_identity.py")
names = arguments[2:] or sorted(n for n in os.listdir(work) if os.path.exists(os.path.join(work, n, "info.json")))


def run_swistrack(folder, info):
    run = os.path.join(folder, "swistrack")
    os.makedirs(run, exist_ok=True)
    length = info["bodyLength"]
    components = [
        '<component type="InputFileAVI"><parameter name="File" value="../video.avi"/></component>',
        '<component type="ConvertInputToGray"><parameter name="Channel" value="-1"/></component>',
        '<component type="BackgroundSubtractionGray"><parameter name="BackgroundImage" value="../background.png"/>'
        f'<parameter name="Mode" value="{info["mode"]}"/><parameter name="CorrectMean" value="false"/></component>',
        f'<component type="ThresholdGray"><parameter name="Threshold" value="{info["threshold"]}"/><parameter name="InvertThreshold" value="false"/></component>',
        '<component type="BinaryMask"><parameter name="MaskImage" value="../mask.png"/><parameter name="Mode" value="black-black"/></component>',
        f'<component type="BlobDetectionSplitting"><parameter name="MinArea" value="{info["minArea"]}"/><parameter name="MaxArea" value="0"/></component>',
        f'<component type="MultiObjectTracking"><parameter name="MaxNumberOfTracks" value="{info["animals"]}"/>'
        f'<parameter name="FixedNumberOfObjects" value="true"/><parameter name="MaxDistance" value="{length:.0f}"/>'
        '<parameter name="SizeWeight" value="0.5"/></component>',
        '<component type="OutputTracksCSV"><parameter name="File" value="tracks.csv"/></component>',
        '<component type="OutputParticlesToFile"/>']
    xml = '<?xml version="1.0" encoding="utf-8"?>\n<swistrack><components>\n' + "\n".join(components) + "\n</components></swistrack>\n"
    open(os.path.join(run, "run.swistrack"), "w").write(xml)
    start = time.time()
    subprocess.run([os.path.join(build, "SwisTrack-batch"), "run.swistrack"], cwd=run, env=dict(os.environ, SWISTRACK_HOME=build),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return os.path.join(run, "testing"), time.time() - start


def evaluate(gt, hypothesis, threshold):
    out = subprocess.run([os.path.join(build, "swistrack-eval"), gt, hypothesis, "--threshold", str(threshold), "--json"], capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


results = {}
summary = os.path.join(work, "results.json")
if os.path.exists(summary):
    results = json.load(open(summary))
for name in names:
    folder = os.path.join(work, name)
    info = json.load(open(os.path.join(folder, "info.json")))
    gt, length = os.path.join(folder, "gt.csv"), info["bodyLength"]
    r = results[name] = {"info": info}
    for version, label in (("idtrackerai_v5", "idtracker.ai v5"), ("idtrackerai_v5_interpolated", "idtracker.ai v5 (interpolated)")):
        if os.path.exists(os.path.join(folder, version + ".csv")):
            r[label] = evaluate(gt, os.path.join(folder, version + ".csv"), length)
    out, seconds = run_swistrack(folder, info)
    r["SwisTrack"] = evaluate(gt, os.path.join(out, "tracks.csv"), length)
    r["SwisTrack"]["fps"] = info["frames"] / seconds
    r["SwisTrack"]["seconds"] = seconds
    reid = ["--distance", f"{length:.0f}"]
    start = time.time()
    subprocess.run([os.path.join(build, "swistrack-reid"), os.path.join(out, "particles.csv"), os.path.join(out, "tracks.csv"),
                    "--out", os.path.join(out, "tracks_reid.csv")] + reid, check=True, stderr=subprocess.DEVNULL)
    r["SwisTrack + identity recovery"] = evaluate(gt, os.path.join(out, "tracks_reid.csv"), length)
    r["SwisTrack + identity recovery"]["seconds"] = seconds + time.time() - start
    if identity_python:
        # The network needs a run of frames in which all animals are alone; without one, train_identity.py fails and
        # the network is not used
        start = time.time()
        trained = subprocess.run([identity_python, train_identity, os.path.join(folder, "video.avi"), os.path.join(out, "particles.csv"),
                                  os.path.join(out, "tracks.csv"), "--animals", str(info["animals"]), "--distance", f"{length:.0f}",
                                  "--out", os.path.join(out, "identity.onnx"), "--particles-out", os.path.join(out, "particles_identity.csv")],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if trained:
            subprocess.run([os.path.join(build, "swistrack-reid"), os.path.join(out, "particles_identity.csv"), os.path.join(out, "tracks.csv"),
                            "--out", os.path.join(out, "tracks_reid_network.csv")] + reid, check=True, stderr=subprocess.DEVNULL)
            reliable = json.load(open(os.path.join(out, "identity.onnx.json")))["reliable"]
            label = "SwisTrack + identity network" + ("" if reliable else " (failed self-check)")
            r[label] = evaluate(gt, os.path.join(out, "tracks_reid_network.csv"), length)
            r[label]["seconds"] = seconds + time.time() - start
        else:
            r["SwisTrack + identity network (no frames with all animals alone)"] = dict(r["SwisTrack + identity recovery"])
        # Contrastive identity learning: global assignment if its self-check passes, otherwise identity recovery with
        # the learned embedding as appearance
        start = time.time()
        subprocess.run([identity_python, contrastive_identity, os.path.join(folder, "video.avi"), os.path.join(out, "particles.csv"),
                        os.path.join(out, "tracks.csv"), "--animals", str(info["animals"]), "--distance", f"{length:.0f}",
                        "--particles-out", os.path.join(out, "particles_contrastive.csv"), "--tracks-out", os.path.join(out, "tracks_contrastive.csv"),
                        "--json", os.path.join(out, "contrastive.json")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if json.load(open(os.path.join(out, "contrastive.json")))["global"]:
            label = "SwisTrack + contrastive identity (global)"
        else:
            label = "SwisTrack + contrastive identity (identity recovery)"
            subprocess.run([os.path.join(build, "swistrack-reid"), os.path.join(out, "particles_contrastive.csv"), os.path.join(out, "tracks.csv"),
                            "--out", os.path.join(out, "tracks_contrastive.csv")] + reid, check=True, stderr=subprocess.DEVNULL)
        r[label] = evaluate(gt, os.path.join(out, "tracks_contrastive.csv"), length)
        r[label]["seconds"] = seconds + time.time() - start
    for label, m in r.items():
        if label != "info":
            print(f"{name} ({info['animals']} animals, {info['frames']} frames)  {label:45s} IDF1 {m['IDF1']:.3f}  MOTA {m['MOTA']:.3f}  ID switches {m['IDSW']}"
                  + (f"  {m['fps']:.0f} frames/s" if "fps" in m else ""), flush=True)
    json.dump(results, open(summary, "w"), indent=1)
