"""Downloads the parts of the 3D-ZeF20 training set needed by the benchmark (top and front frames, ground truth,
calibration) from MOTChallenge, without downloading the whole 14 GB archive (HTTP range requests).

Usage: python fetch.py DATA_DIR [ZebraFish-01 ZebraFish-02 ...]    (requires: pip install remotezip)
"""
import os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from remotezip import RemoteZip

URL = "https://motchallenge.net/data/3DZeF20.zip"
out = sys.argv[1]
sequences = sys.argv[2:] or ["ZebraFish-01", "ZebraFish-02", "ZebraFish-03", "ZebraFish-04"]
with RemoteZip(URL) as z:
    names = [i.filename for i in z.infolist() if not i.filename.endswith("/") and any(f"/train/{s}/" in i.filename for s in sequences)]
print(f"{len(names)} files", flush=True)

local = threading.local()


def fetch(name):
    if not hasattr(local, "zip"): local.zip = RemoteZip(URL)
    target = os.path.join(out, name)
    if os.path.exists(target): return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with local.zip.open(name) as src, open(target + ".part", "wb") as dst: dst.write(src.read())
    os.rename(target + ".part", target)


with ThreadPoolExecutor(16) as pool:
    for k, _ in enumerate(pool.map(fetch, names), 1):
        if k % 500 == 0: print(k, flush=True)
print("done")
