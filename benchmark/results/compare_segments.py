"""First segment (development) versus middle segment (held out) of the idtracker.ai benchmark videos: the table and
summary numbers of the held-out test. Usage: python compare_segments.py"""
import json, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__))
first = json.load(open(os.path.join(D, "idtrackerai_first_segment.json")))
later = json.load(open(os.path.join(D, "idtrackerai_middle_segment.json")))
seeds = json.load(open(os.path.join(D, "idtrackerai_middle_segment_seeds.json")))
order = sorted(later, key=lambda n: (["drosophila", "mice", "zebrafish"].index(n.split("_")[0]), later[n]["info"]["animals"], n))
contrastive = lambda r: r[[k for k in r if k.startswith("SwisTrack + contrastive identity")][0]]
rows, diffs, vs_idt = [], {}, {}
print("| Video | Animals | Frames (first / middle) | Start | Motion only (first / middle) | Contrastive, seed 0 (first / middle) | Three seeds, middle | idtracker.ai 5 (first / middle) | idtracker.ai 5 interpolated, middle |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for n in order:
    a, b = first[n], later[n]
    ca, cb = contrastive(a), contrastive(b)
    s = [cb["IDF1"]] + [seeds[f"{n}/{k}"]["IDF1"] for k in (1, 2) if f"{n}/{k}" in seeds]
    lo, hi = min(s) * 100, max(s) * 100
    method = "global" if "global" in [k for k in b if k.startswith("SwisTrack + contrastive")][0] else "recovery"
    diffs[n] = (cb["IDF1"] - ca["IDF1"]) * 100
    vs_idt[n] = (cb["IDF1"] - b["idtracker.ai v5"]["IDF1"]) * 100
    print(f"| {n} | {b['info']['animals']} | {a['info']['frames']} / {b['info']['frames']} | {b['info']['start']} | "
          f"{a['SwisTrack']['IDF1'] * 100:.2f} / {b['SwisTrack']['IDF1'] * 100:.2f} | {ca['IDF1'] * 100:.2f} / {cb['IDF1'] * 100:.2f} ({method}) | "
          f"{lo:.2f}" + (f"–{hi:.2f}" if f"{lo:.2f}" != f"{hi:.2f}" else "") +
          f" | {a['idtracker.ai v5']['IDF1'] * 100:.2f} / {b['idtracker.ai v5']['IDF1'] * 100:.2f} | {b['idtracker.ai v5 (interpolated)']['IDF1'] * 100:.2f} |")
print()
for sp in ["drosophila", "mice", "zebrafish"]:
    ns = [n for n in order if n.startswith(sp)]
    if ns:
        print(sp, len(ns), "median contrastive first", f"{st.median(contrastive(first[n])['IDF1'] * 100 for n in ns):.2f}",
              "middle", f"{st.median(contrastive(later[n])['IDF1'] * 100 for n in ns):.2f}",
              "| idtracker.ai 5 middle", f"{st.median(later[n]['idtracker.ai v5']['IDF1'] * 100 for n in ns):.2f}")
print("middle minus first (points):", {n: round(v, 2) for n, v in diffs.items()})
print("middle, ours minus idtracker.ai 5 (points):", {n: round(v, 2) for n, v in vs_idt.items()})
print("at least 99% middle:", sum(contrastive(later[n])["IDF1"] >= 0.99 for n in order), "of", len(order))
