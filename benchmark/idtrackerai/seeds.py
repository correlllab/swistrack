"""Seeds 1 and 2 of contrastive identity learning (Code/tools/contrastive_identity.py, unchanged) on clips that run.py has
already tracked; seed 0 is run.py's own result. Results are added to OUT.json, so an interrupted run can be resumed.

Usage: python seeds.py BUILD_DIR WORK_DIR OUT.json [--python PYTHON] [drosophila_10 ...]
  BUILD_DIR  build folder with swistrack-reid and swistrack-eval
  WORK_DIR   folder prepared by prepare.py and tracked by run.py
  names      videos to run (default: every folder in WORK_DIR)"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "..", "Code", "tools", "contrastive_identity.py")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("build"); p.add_argument("work"); p.add_argument("results")
p.add_argument("--python", default=sys.executable, help="Python with PyTorch for the identity tool (default: this one)")
p.add_argument("names", nargs="*")
a = p.parse_intermixed_args()
names = a.names or sorted(n for n in os.listdir(a.work) if os.path.isdir(os.path.join(a.work, n)))
R = json.load(open(a.results)) if os.path.exists(a.results) else {}
for name in names:
    for seed in (1, 2):
        key = f"{name}/{seed}"
        if key in R:
            continue
        folder = os.path.join(a.work, name); out = os.path.join(folder, "swistrack", "testing")
        info = json.load(open(os.path.join(folder, "info.json"))); length = info["bodyLength"]
        tracks_out = os.path.join(out, f"tracks_contrastive_s{seed}.csv")
        start = time.time()
        subprocess.run([a.python, TOOL, os.path.join(folder, "video.avi"), os.path.join(out, "particles.csv"), os.path.join(out, "tracks.csv"),
                        "--animals", str(info["animals"]), "--distance", f"{length:.0f}", "--seed", str(seed),
                        "--particles-out", os.path.join(out, f"particles_contrastive_s{seed}.csv"), "--tracks-out", tracks_out,
                        "--json", os.path.join(out, f"contrastive_s{seed}.json")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        g = json.load(open(os.path.join(out, f"contrastive_s{seed}.json")))["global"]
        if not g:
            subprocess.run([os.path.join(a.build, "swistrack-reid"), os.path.join(out, f"particles_contrastive_s{seed}.csv"), os.path.join(out, "tracks.csv"),
                            "--out", tracks_out, "--distance", f"{length:.0f}"], check=True, stderr=subprocess.DEVNULL)
        stage = time.time() - start
        ev = subprocess.run([os.path.join(a.build, "swistrack-eval"), os.path.join(folder, "gt.csv"), tracks_out, "--threshold", str(length), "--json"],
                            capture_output=True, text=True).stdout
        r = json.loads(ev.strip().splitlines()[-1]); r["stage"] = stage; r["global"] = g
        R[key] = r
        print(f"{key} IDF1 {r['IDF1']:.4f} global {g} stage {stage:.0f} s", flush=True)
        json.dump(R, open(a.results, "w"), indent=1)
