"""The results table of benchmark/idtrackerai/README.md (contrastive identity learning, three seeds) and the summary
numbers quoted in the article. Usage: python benchmark/results/readme_table.py   (requires numpy, opencv-python,
matplotlib, scipy: it uses functions of benchmark/figures/figures.py)"""
import json, os, statistics as st
here = os.path.dirname(os.path.abspath(__file__))
fig_py = os.path.join(here, "..", "figures", "figures.py")
src = open(fig_py).read().split("\nif __name__")[0]
g = {"__name__": "figures", "__file__": fig_py}
exec(compile(src, fig_py, "exec"), g)
paper = g["idt_paper"](); v6, trex = paper["idtracker.ai version 6"], paper["trex"]
R = json.load(open(os.path.join(here, "idtrackerai_first_segment.json")))
plain, final = g["idt_swistrack_times"](R)
order = sorted(R, key=lambda n: (["drosophila", "mice", "zebrafish"].index(n.split("_")[0]), R[n]["info"]["animals"], n))
lines = ["| Video | Animals | Frames | Motion only | Hand-crafted features or network | Contrastive identity | Three seeds | ID switches | Tracking | Identity stage | idtracker.ai 6 | TRex |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
ratios = []
for n in order:
    r, i = R[n], R[n]["info"]
    key = [k for k in r if k.startswith("SwisTrack + contrastive identity")][0]
    e = r[key]; hand = g["idt_handcrafted"](r)
    mark = " (network)" if "SwisTrack + identity network" in r else ""
    method = "global" if "global" in key else "recovery"
    lo, hi = min(e["seeds"]) * 100, max(e["seeds"]) * 100
    seeds = f"{lo:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}–{hi:.2f}"
    if n in v6: ratios.append(final[n] / (i["frames"] / i["fps"]))
    lines.append(f"| {n} | {i['animals']} | {i['frames']} | {r['SwisTrack']['IDF1'] * 100:.2f} | {hand['IDF1'] * 100:.2f}{mark} | "
                 f"{e['IDF1'] * 100:.2f} ({method}) | {seeds} | {e['IDSW']} | {i['frames'] / plain[n]:.0f} frames/s | {e['stage']:.0f} s | "
                 + (f"{v6[n][0]:.2f} | {trex[n][0]:.2f} |" if n in v6 else "– | – |"))
print("\n".join(lines)); print()
paper_names = [n for n in R if n in v6]
for sp in ["drosophila", "mice", "zebrafish"]:
    ns = [n for n in paper_names if n.startswith(sp)]
    ours = [g["idt_final"](R[n])["IDF1"] * 100 for n in ns]
    print(sp, len(ns), f"median {st.median(ours):.2f}", f"v6 {st.median(v6[n][0] for n in ns):.2f}", f"trex {st.median(trex[n][0] for n in ns):.2f}")
f = [g["idt_final"](R[n])["IDF1"] * 100 for n in paper_names]
print("at least 99%:", sum(x >= 99 for x in f), "of", len(f), "; below:", sorted((round(g["idt_final"](R[n])["IDF1"] * 100, 2), n) for n in paper_names if g["idt_final"](R[n])["IDF1"] < 0.99))
zf = [n for n in paper_names if n.startswith("zebrafish")]
print("zebrafish min", min(g["idt_final"](R[n])["IDF1"] for n in zf) * 100, "; idt better on", sum(v6[n][0] > g["idt_final"](R[n])["IDF1"] * 100 for n in zf), "of", len(zf))
print("hand >= ours violations:", [n for n in paper_names if g["idt_final"](R[n])["IDF1"] < g["idt_handcrafted"](R[n])["IDF1"] - 1e-9])
spread = {n: (max(g["idt_final"](R[n])["seeds"]) - min(g["idt_final"](R[n])["seeds"])) * 100 for n in paper_names}
print("max seed spread", max(spread.items(), key=lambda x: x[1]), "; identical on", sum(v < 1e-6 for v in spread.values()))
print(f"total time / duration: {min(ratios):.2f}-{max(ratios):.2f}, median {st.median(ratios):.2f}")
print("stage range non-mice", min(R[n][k]['stage'] for n in R for k in R[n] if k.startswith('SwisTrack + contrastive') and not n.startswith('mice')),
      max(R[n][k]['stage'] for n in R for k in R[n] if k.startswith('SwisTrack + contrastive') and not n.startswith('mice')))
