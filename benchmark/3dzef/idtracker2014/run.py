"""Tracks prepared 3D-ZeF sequences with the original idTracker (2014) under GNU Octave and scores them like run.py.

Usage: python run.py BUILD_DIR WORK_DIR IDTRACKER_DIR [ZebraFish-02 ...]
       (IDTRACKER_DIR is the work folder made by setup.py; requires ffmpeg and octave-cli)
"""
import json, os, subprocess, sys, time

build, work, idtracker = (os.path.abspath(a) for a in sys.argv[1:4])
sequences = sys.argv[4:] or ["ZebraFish-02", "ZebraFish-03", "ZebraFish-04"]
FISH = {"ZebraFish-01": 2, "ZebraFish-02": 5, "ZebraFish-03": 2, "ZebraFish-04": 5}
here = os.path.dirname(os.path.abspath(__file__))
THRESHOLD, MIN_PIXELS = 0.75, 60  # darker than 0.75 x mean intensity (about the SwisTrack segmentation), 60 pixels

results = {}
for seq in sequences:
    folder = os.path.join(work, seq)
    run = os.path.join(folder, "idtracker2014")
    os.makedirs(run, exist_ok=True)
    raw = os.path.join(run, "video.raw")
    if not os.path.exists(raw):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(folder, "video.avi"), "-pix_fmt", "gray", "-f", "rawvideo", raw], check=True)
        open(raw + ".txt", "w").write("1352 760 60\n")
    start = time.time()
    with open(os.path.join(run, "octave.log"), "w") as log:
        subprocess.run(["octave-cli", "-W", os.path.join(here, "run_idtracker.m"), idtracker, run, str(FISH[seq]), str(THRESHOLD), str(MIN_PIXELS)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    seconds = time.time() - start
    tracks = os.path.join(run, "tracks.csv")
    subprocess.run([sys.executable, os.path.join(here, "traj2csv.py"), os.path.join(run, "trajectories_nogaps.txt"), tracks], check=True)
    out = subprocess.run([os.path.join(build, "swistrack-eval"), os.path.join(folder, "gt.csv"), tracks, "--threshold", "40", "--json"],
                         capture_output=True, text=True).stdout
    m = results[seq] = dict(json.loads(out.strip().splitlines()[-1]), seconds=round(seconds, 1))
    print(f"{seq} ({FISH[seq]} fish)  idTracker (2014)  IDF1 {m['IDF1']:.3f}  MOTA {m['MOTA']:.3f}  ID switches {m['IDSW']}  {seconds:.0f} s", flush=True)
json.dump(results, open(os.path.join(work, "results_idtracker2014.json"), "w"), indent=1)
