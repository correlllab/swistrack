"""Downloads the idtracker.ai benchmark (Torrents et al., eLife 2025) from its public Google Drive data repository
(linked from https://idtracker.ai/): for each tracked session, the human-validated ground truth, idtracker.ai's own
output (version 5.2.5, without and with interpolation through crossings; session.json has its parameters), and the first part
of the video (the videos are 4-20 GB each; --megabytes sets how much of each is downloaded).

Usage: python fetch.py DATA_DIR [--megabytes 1200] [--parallel 4] [drosophila_10 ...]    (requires curl)

Google Drive limits how often a large file can be downloaded ("Quota exceeded"); such videos are skipped and can be
fetched by running the script again later (up to 24 hours).
"""
import html, os, re, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = "1kAB2CDMmgoMtgFQ_q1e8Y4jhIdbxKhUv"
arguments = sys.argv[1:]
options = {"--megabytes": 1200, "--parallel": 4}
for key in options:
    if key in arguments:
        k = arguments.index(key)
        options[key] = int(arguments[k + 1])
        del arguments[k:k + 2]
data, selection = arguments[0], set(arguments[1:])


def folder(file_id):
    page = urllib.request.urlopen(f"https://drive.google.com/embeddedfolderview?id={file_id}").read().decode()
    return {html.unescape(n): i for i, n in re.findall(r'<div class="flip-entry" id="entry-([^"]+)".*?<div class="flip-entry-title">(.*?)</div>', page, re.S)}


def download(file_id, path, nbytes=None):
    if os.path.exists(path):
        return "exists"
    command = ["curl", "-sfL", "--retry", "5", "-o", path + ".part", f"https://drive.usercontent.google.com/download?id={file_id}&confirm=t"]
    if nbytes:
        command[1:1] = ["-r", f"0-{nbytes - 1}"]
    subprocess.run(command, check=True)
    if os.path.getsize(path + ".part") < 100_000 and b"Quota exceeded" in open(path + ".part", "rb").read():
        os.remove(path + ".part")
        return "quota exceeded (try again later)"
    os.rename(path + ".part", path)
    return "ok"


top = folder(ROOT)
videos, sessions = folder(top["videos"]), folder(top["tracked_sessions"])
jobs = []
for session, session_id in sorted(sessions.items()):
    name = session.replace("session_", "")
    if selection and name not in selection:
        continue
    target = os.path.join(data, name)
    os.makedirs(target, exist_ok=True)
    files = folder(session_id)
    trajectories = folder(files["trajectories"])
    jobs += [(files["session.json"], os.path.join(target, "session.json"), None),
             (trajectories["validated.npy"], os.path.join(target, "validated.npy"), None),
             (trajectories["with_gaps.npy"], os.path.join(target, "idtrackerai_v5.npy"), None),
             (trajectories["without_gaps.npy"], os.path.join(target, "idtrackerai_v5_interpolated.npy"), None),
             (videos[name + ".avi"], os.path.join(target, "video_head.avi"), options["--megabytes"] * 1_000_000)]


def run(job):
    try:
        print(download(*job), job[1], flush=True)
    except Exception as e:
        print("failed", job[1], e, flush=True)


with ThreadPoolExecutor(options["--parallel"]) as pool:
    list(pool.map(run, jobs))
