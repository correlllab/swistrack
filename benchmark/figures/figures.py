"""Figures 1-6 of the SwisTrack article (Correll 2026). See README.md for what each figure needs.

Usage: python benchmark/figures/figures.py [--data DIR] [--out DIR] [1 2 3 4 5 6]
  --data  folder with the benchmark runs and video frames used by Figures 1-4 and 6 (default: $SWISTRACK_FIGURE_DATA)
  --out   folder for the PNG files (default: ./figures-out)
Figure 5 needs only the results in benchmark/results; Figure 6a only the git history of this repository."""
import csv, collections, json, os, subprocess, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RESULTS = os.path.join(REPO, "benchmark", "results")
BUILD = os.environ.get("SWISTRACK_BUILD", os.path.join(REPO, "build"))   # for swistrack-eval
BENCH = os.environ.get("SWISTRACK_FIGURE_DATA", "figure-data")
ZEF = os.path.join(BENCH, "zefrun")
OUT = "figures-out"
GITLOG_RANGE = "e8c143d^..a4e028f"   # the commits of the development described in the article

plt.rcParams.update({"font.family": "Helvetica", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220, "pdf.fonttype": 42})
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8d8b85", "#e4e3df"
BLUE = {"250": "#86b6ef", "400": "#3987e5", "450": "#2a78d6", "550": "#1c5cab", "650": "#104281", "700": "#0d366b"}
ORANGE, AQUA, GRAY = "#eb6834", "#1baf7a", "#b9b8b2"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
W = 7.2  # figure width in inches (183 mm, two columns)


def label(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right", color=INK)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def box(ax, x, y, w, h, text, fc, ec, color=INK, size=6.5, weight="normal", r=0.012, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=0.6))
    ax.text(x + (w / 2 if ha == "center" else 0.012), y + h / 2, text, ha=ha, va="center", fontsize=size, color=color,
            fontweight=weight, linespacing=1.25)


def arrow(ax, a, b, color=INK2, rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------------------------------------------- Figure 1
def figure1():
    fig = plt.figure(figsize=(W, 5.6))
    # (a) building blocks
    ax = fig.add_axes([0, 0.62, 1, 0.37]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    label(ax, "a", 0.01, 0.95)
    stages = [("Input", "video files\ncameras\n(USB, GigE)"),
              ("Preprocessing", "background\nsubtraction\n(fixed, adaptive)\nthreshold, mask"),
              ("Detection", "blobs\n+ splitting of\ntouching animals\nfiducial markers\nDNN (ONNX, YOLO)"),
              ("Tracking", "nearest neighbor\nmulti-object:\nKalman, optimal\nassignment,\nByteTrack, OC-SORT"),
              ("Identity", "apparent size\nidentity recovery\nidentity network"),
              ("3D", "calibrated\ncameras\ntriangulation\n3D tracks"),
              ("Output", "tracks (CSV)\ndetections\nlive (TCP)")]
    n, x0, gap = len(stages), 0.03, 0.012
    w = (1 - x0 - 0.01 - gap * (n - 1)) / n
    new = {"Detection", "Tracking", "Identity", "3D"}
    for i, (name, items) in enumerate(stages):
        x = x0 + i * (w + gap)
        box(ax, x, 0.70, w, 0.13, name, BLUE["450"] if name in new else "#e9eef6", BLUE["450"],
            color="white" if name in new else INK, weight="bold", size=7)
        ax.text(x + w / 2, 0.66, items, ha="center", va="top", fontsize=6.2, color=INK2, linespacing=1.3)
        if i < n - 1:
            arrow(ax, (x + w + 0.001, 0.765), (x + w + gap - 0.001, 0.765))
    box(ax, x0, 0.10, 1 - x0 - 0.01, 0.15,
        "Tools and checks:  swistrack-synth (synthetic videos with ground truth)  ·  swistrack-eval (MOTA, IDF1, HOTA)  ·  swistrack-reid  ·  swistrack-3d\n"
        "unit tests  ·  continuous integration on Linux, macOS and Windows  ·  benchmarks on synthetic and real videos",
        "#f4f3f0", GRAY, size=6.3)
    ax.text(x0, 0.92, "Pipelines of components (XML), run headless or in the graphical interface",
            fontsize=7, color=INK, va="center")
    ax.text(0.99, 0.92, "dark: added or rewritten with the agent", fontsize=6.2, color=INK2, va="center", ha="right")

    # (b) agent workflow
    ax = fig.add_axes([0, 0.33, 1, 0.29]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    label(ax, "b", 0.01, 0.95)
    box(ax, 0.03, 0.30, 0.15, 0.42, "User\n\nsample videos\nproblem description\njudges the result", "#fdf0ea", ORANGE, size=6.5)
    box(ax, 0.83, 0.30, 0.16, 0.42, "Repository\n\nREADME for agents\nbuilding blocks\nbenchmarks, tests", "#e9eef6", BLUE["450"], size=6.5)
    steps = ["build and test\non the user's\ncomputer", "assemble and\ntune a pipeline", "measure\naccuracy\n(swistrack-eval)",
             "write a new\ncomponent\nif needed"]
    ax.text(0.485, 0.82, "Coding agent", ha="center", fontsize=7, fontweight="bold", color=INK)
    sx, sw = 0.225, 0.115
    for i, s in enumerate(steps):
        x = sx + i * (sw + 0.017)
        box(ax, x, 0.36, sw, 0.38, s, "white", MUTED, size=6.2)
        if i < 3:
            arrow(ax, (x + sw, 0.55), (x + sw + 0.017, 0.55))
    arrow(ax, (sx + 3 * (sw + 0.017) + sw / 2, 0.36), (sx + 1 * (sw + 0.017) + sw / 2, 0.36), rad=-0.35, color=MUTED)
    ax.text(sx + 2 * (sw + 0.017) + sw / 2, 0.06, "iterate until the accuracy suffices", ha="center", fontsize=6.2, color=INK2)
    arrow(ax, (0.18, 0.55), (sx - 0.003, 0.55))
    arrow(ax, (0.83, 0.66), (sx + 3 * (sw + 0.017) + sw + 0.003, 0.66), color=BLUE["450"])
    arrow(ax, (sx + 3 * (sw + 0.017) + sw + 0.003, 0.46), (0.83, 0.46), color=ORANGE)
    ax.text(0.788, 0.70, "instructions", ha="center", fontsize=6, color=BLUE["550"])
    ax.text(0.788, 0.38, "pull request", ha="center", fontsize=6, color="#b8481d")
    ax.text(0.105, 0.22, "results: tracks, accuracy", ha="center", fontsize=6, color=INK2)

    # (c) example pipelines (frames of the overview video)
    q = {"TL": (14, 8, 353, 173, 633), "TR": (18, 8, 355, 646, 1108), "BL": (21, 367, 712, 173, 633), "BR": (25, 367, 712, 646, 1107)}
    for i, k in enumerate(["TL", "TR", "BL", "BR"]):
        t, a, b, c, d = q[k]
        im = rgb(os.path.join(BENCH, f"g_{t}.png"))[a + 4:b - 4, c + 4:d - 4]
        ax = fig.add_axes([0.005 + i * 0.25, 0.0, 0.24, 0.30]); ax.imshow(im); ax.axis("off")
        if i == 0:
            label(ax, "c", 0.04, 1.0)
    save(fig, "fig1")


# ---------------------------------------------------------------------------------------------------- Figure 2
def figure2():
    scen = ["fish\n(10 animals)", "crowded\n(30)", "occlusion\n(8)", "fast\nmaneuvers (8)", "noise, false\npositives (10)"]
    idf1 = {"nearest neighbor (classic)": [0.760, 0.542, 0.459, 0.484, 0.680],
            "multi-object tracking": [0.976, 0.747, 0.784, 0.781, 0.880],
            "+ blob splitting, known number": [0.976, 0.950, 0.946, 0.908, 0.978]}
    sw = {"nearest neighbor (classic)": [15.3, 107.3, 36.7, 39.7, 19.7],
          "multi-object tracking": [3.3, 39.7, 11.3, 6.0, 7.3],
          "+ blob splitting, known number": [0.7, 6.7, 2.0, 2.0, 0.0]}
    colors = [GRAY, BLUE["250"], BLUE["550"]]
    fig = plt.figure(figsize=(W, 2.6))
    for j, (data, title, fmt) in enumerate([(idf1, "Identity accuracy (IDF1)", "{:.2f}"), (sw, "Identity switches per 600 frames", "{:.0f}")]):
        ax = fig.add_axes([0.07 + j * 0.30, 0.14, 0.25, 0.70])
        y = np.arange(len(scen))
        for k, (name, v) in enumerate(data.items()):
            pos = y + (k - 1) * 0.27
            ax.barh(pos, v, height=0.25, color=colors[k], edgecolor="white", linewidth=0.5, label=name)
            for p, val in zip(pos, v):
                ax.text(val + (0.01 if j == 0 else 1.5), p, fmt.format(val), va="center", fontsize=5.5, color=INK2)
        ax.set_yticks(y); ax.set_yticklabels(scen if j == 0 else []); ax.invert_yaxis()
        ax.set_xlim(0, 1.12 if j == 0 else 125); ax.set_title(title, loc="left", color=INK)
        ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
        label(ax, "ab"[j], -0.03 if j else -0.42)
        if j == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(-0.42, 1.10), ncol=3, frameon=False, handlelength=1, columnspacing=1.2)
    im = rgb(os.path.join(BENCH, "ba_71.png"))
    for k, (x0, title) in enumerate([(43, "nearest neighbor"), (651, "multi-object tracking")]):
        ax = fig.add_axes([0.66 + k * 0.17, 0.14, 0.165, 0.62]); ax.imshow(im[154:592, x0:x0 + 586]); ax.axis("off")
        ax.set_title(title, fontsize=6.2, color=INK, loc="left")
        if k == 0:
            label(ax, "c", -0.06, 1.13)
    fig.text(0.66, 0.06, "Recorded video of 10 cockroaches: track IDs created so far", fontsize=6.2, color=INK2)
    save(fig, "fig2")


# ---------------------------------------------------------------------------------------------------- tracks
def load(path):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        d[int(float(r["frame"]))][r["id"]] = (float(r["x"]), float(r["y"]))
    return d


def identity_status(gt_path, hyp_path, threshold=40.0):
    """Per ground-truth animal and frame: 1 correct identity, 2 wrong identity, 0 missed (global mapping as in IDF1)."""
    gt, hy = load(gt_path), load(hyp_path)
    frames = sorted(gt)
    gids = sorted({g for f in frames for g in gt[f]}, key=lambda s: int(s))
    match = {}
    for f in frames:
        g, h = list(gt[f].items()), list(hy.get(f, {}).items())
        if not h:
            continue
        C = np.array([[np.hypot(a[0] - b[0], a[1] - b[1]) for _, b in h] for _, a in g])
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] <= threshold:
                match[(f, g[i][0])] = h[j][0]
    hids = sorted(set(match.values()))
    M = np.zeros((len(gids), len(hids)))
    for (f, g), h in match.items():
        M[gids.index(g), hids.index(h)] += 1
    r, c = linear_sum_assignment(-M)
    mapping = {gids[i]: hids[j] for i, j in zip(r, c)}
    S = np.zeros((len(gids), len(frames)), int)
    for k, f in enumerate(frames):
        for i, g in enumerate(gids):
            if (f, g) in match:
                S[i, k] = 1 if match[(f, g)] == mapping.get(g) else 2
    return S, frames, gids


def idf1(gt_path, hyp_path, threshold=40):
    out = subprocess.run([os.path.join(BUILD, "swistrack-eval"), gt_path, hyp_path, "--threshold", str(threshold), "--json"],
                         capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def timeline(ax, S, title, show_x=True):
    from matplotlib.colors import ListedColormap
    ax.imshow(S, aspect="auto", interpolation="nearest", cmap=ListedColormap(["#d9d8d3", BLUE["450"], ORANGE]), vmin=0, vmax=2,
              extent=(0, S.shape[1] / 60, S.shape[0] + 0.5, 0.5))
    for i in range(1, S.shape[0]):
        ax.axhline(i + 0.5, color="white", lw=1.2)
    ax.set_yticks(range(1, S.shape[0] + 1)); ax.set_yticklabels([f"fish {i}" for i in range(1, S.shape[0] + 1)], fontsize=5.5)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=6.5, color=INK, pad=2)
    if show_x:
        ax.set_xlabel("time (s)")
    else:
        ax.set_xticklabels([])


# ---------------------------------------------------------------------------------------------------- Figure 3
def figure3():
    seq = os.path.join(ZEF, "ZebraFish-04")
    fig = plt.figure(figsize=(W, 4.9))
    # (a) top view with tracks, front view
    frame_index = 300
    cap = cv2.VideoCapture(os.path.join(seq, "video.avi")); cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, top = cap.read(); top = cv2.cvtColor(top, cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(os.path.join(seq, "front", "video.avi")); cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, front = cap.read(); front = cv2.cvtColor(front, cv2.COLOR_BGR2RGB)
    tracks = load(os.path.join(seq, "track_size0.5", "testing", "tracks_reid.csv"))
    ax = fig.add_axes([0.0, 0.50, 0.30, 0.44]); ax.imshow(top[20:740, 280:1000]); ax.axis("off")
    ids = sorted({i for f in tracks for i in tracks[f]}, key=int)
    for k, i in enumerate(ids):
        pts = np.array([tracks[f][i] for f in range(frame_index - 90, frame_index + 1) if i in tracks.get(f, {})])
        pts = pts - [280, 20]
        ax.plot(pts[:, 0], pts[:, 1], color=CAT[k], lw=1.2, solid_capstyle="round")
        ax.plot(*pts[-1], "o", ms=3.5, color=CAT[k], mec="white", mew=0.6)
        ax.text(pts[-1, 0] + 14, pts[-1, 1] - 10, str(k + 1), fontsize=6.5, color=INK, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_title("top view: SwisTrack tracks (last 1.5 s)", loc="left", fontsize=6.5, color=INK)
    label(ax, "a", 0.0, 1.07)
    ax = fig.add_axes([0.0, 0.10, 0.30, 0.30]); ax.imshow(front[150:560, 160:1220]); ax.axis("off")
    ax.set_title("front view (second camera, for 3D)", loc="left", fontsize=6.5, color=INK)

    # (b) IDF1 per sequence and method
    methods = ["top view", "+ size cue", "+ identity recovery", "two cameras (3D)", "idTracker (2014)", "idtracker.ai 6"]
    colors = [BLUE["250"], BLUE["400"], BLUE["550"], BLUE["700"], ORANGE, AQUA]
    data = {"ZebraFish-01\n2 fish": [0.761, 0.777, 0.777, None, None, None],
            "ZebraFish-02\n5 fish": [0.654, 0.756, 0.825, 0.633, 0.623, 0.428],
            "ZebraFish-03\n2 fish": [0.986, 0.986, 0.986, 1.000, 0.853, 0.974],
            "ZebraFish-04\n5 fish": [0.678, 0.812, 0.988, 0.897, 0.915, 0.992]}
    ax = fig.add_axes([0.40, 0.56, 0.59, 0.36])
    bw = 0.13
    for k, m in enumerate(methods):
        for s, (name, v) in enumerate(data.items()):
            x = s + (k - 2.5) * bw
            if v[k] is None:
                ax.text(x, 0.02, "–", ha="center", fontsize=6, color=MUTED)
                continue
            ax.bar(x, v[k], width=bw * 0.92, color=colors[k], label=m if s == 1 else None)
            ax.text(x, v[k] + 0.015, f"{v[k]:.2f}"[1:] if v[k] < 1 else "1.0", ha="center", fontsize=4.8, color=INK2, rotation=90, va="bottom")
    ax.set_xticks(range(4)); ax.set_xticklabels(list(data)); ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("IDF1"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1, columnspacing=1.0)
    label(ax, "b", -0.07, 1.12)
    ax.text(0.0, -0.30, "SwisTrack variants in blue (each adds to the previous; 3D: top view + size cue + front camera)",
            transform=ax.transAxes, fontsize=6, color=INK2)

    # (c) processing time
    ax = fig.add_axes([0.53, 0.07, 0.46, 0.27])
    seqs = ["ZebraFish-02 (900 frames)", "ZebraFish-03 (1800 frames)", "ZebraFish-04 (910 frames)"]
    times = {"SwisTrack (live)": ([3.0, 3.9, 2.9], BLUE["550"]),
             "idTracker 2014 (offline)": ([34.4, 32.0, 40.6], ORANGE),
             "idtracker.ai 6 (offline)": ([41 * 60, 35 * 60, 67 * 60], AQUA)}
    y = np.arange(3)
    for k, (name, (v, c)) in enumerate(times.items()):
        pos = y + (k - 1) * 0.27
        ax.barh(pos, v, height=0.25, color=c, label=name, edgecolor="white", linewidth=0.5)
        for p, t in zip(pos, v):
            ax.text(t * 1.15, p, f"{t:.0f} s" if t < 100 else f"{t / 60:.0f} min", va="center", fontsize=5.5, color=INK2)
    ax.set_xscale("log"); ax.set_xlim(1, 20000); ax.set_yticks(y); ax.set_yticklabels(seqs); ax.invert_yaxis()
    ax.set_xlabel("processing time per sequence (s, log scale), Apple M4 Pro laptop")
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1, columnspacing=1.0)
    label(ax, "c", -0.30, 1.12)
    save(fig, "fig3")


# ---------------------------------------------------------------------------------------------------- Figure 4
def swap_crop(S, frames, gt):
    """The first lasting identity swap of the plain tracker (correct, then wrong for at least 1 s), cropped around the
    two animals involved, in the frame before the swap in which they form the fewest blobs."""
    for k in range(1, S.shape[1] - 60):
        bad = [i for i in range(S.shape[0]) if S[i, k - 1] == 1 and (S[i, k:k + 60] == 2).all()]
        if bad:
            break
    f = frames[k]
    ids = sorted(gt[f], key=int)
    a = np.array(gt[f][ids[bad[0]]])
    others = [i for i in range(len(ids)) if i != bad[0]]
    b = min((np.hypot(*(np.array(gt[f][ids[i]]) - a)), i) for i in others)[1]
    involved = [bad[0], b]
    seq = os.path.join(ZEF, "ZebraFish-04")
    bg = cv2.imread(os.path.join(seq, "background.png"), cv2.IMREAD_GRAYSCALE)
    cap = cv2.VideoCapture(os.path.join(seq, "video.avi"))
    r = 75
    best = None
    for g in range(max(0, f - 30), f + 1):
        p = np.array([gt[g][ids[i]] for i in involved])
        cx, cy = p.mean(axis=0).astype(int)
        cap.set(cv2.CAP_PROP_POS_FRAMES, g); ok, im = cap.read()
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        binary = (cv2.subtract(bg, gray) > 40).astype(np.uint8)
        crop = binary[cy - r:cy + r, cx - r:cx + r]
        n, _, st, _ = cv2.connectedComponentsWithStats(crop)
        areas = sorted(st[1:, cv2.CC_STAT_AREA], reverse=True)
        score = (-areas[0] if areas else 0)
        if best is None or score < best[0]:
            best = (score, g, cv2.cvtColor(im, cv2.COLOR_BGR2RGB)[cy - r:cy + r, cx - r:cx + r], crop * 255)
    print("swap at frame", f, "fish", [i + 1 for i in involved], "crop frame", best[1])
    return f, best[1], best[2], best[3]


def figure4():
    seq = os.path.join(ZEF, "ZebraFish-04")
    gt_path = os.path.join(seq, "gt.csv")
    runs = [("SwisTrack, top view", os.path.join(seq, "track_size0", "testing", "tracks.csv")),
            ("idtracker.ai 6", os.path.join(BENCH, "idt", "ZebraFish-04.csv")),
            ("SwisTrack, top view + size cue + identity recovery", os.path.join(seq, "track_size0.5", "testing", "tracks_reid.csv")),
            ("SwisTrack, top view + identity network", os.path.join(seq, "track_size0", "testing", "tracks_reid_network.csv"))]
    status = {}
    for name, path in runs:
        S, frames, gids = identity_status(gt_path, path)
        m = idf1(gt_path, path)
        status[name] = (S, m["IDF1"], m["IDSW"])
        print(name, "IDF1", m["IDF1"], "IDSW", m["IDSW"], "wrong fraction", round((S == 2).mean(), 3))
    gt = load(gt_path)
    fig = plt.figure(figsize=(W, 6.0))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE["450"], label="correct identity"), Patch(color=ORANGE, label="wrong identity (swapped)"),
                        Patch(color="#d9d8d3", label="not tracked")], loc="upper right", bbox_to_anchor=(0.99, 1.0), ncol=3,
               frameon=False, handlelength=1)
    # (a) failure: crop at the first lasting swap; timelines of the plain tracker and idtracker.ai
    S0 = status[runs[0][0]][0]
    f_swap, g, raw, binary = swap_crop(S0, frames, gt)
    for k, (im, t) in enumerate([(raw, f"video, t = {g / 60:.1f} s"), (binary, "segmentation")]):
        ax = fig.add_axes([0.0 + k * 0.135, 0.755, 0.125, 0.18]); ax.imshow(im, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRAY); sp.set_linewidth(0.6)
        ax.set_title(t, fontsize=6.2, color=INK, loc="left", pad=2)
        if k == 0:
            label(ax, "a", 0.03, 1.12)
    fig.text(0.0, 0.735, "Two touching fish form one large blob and\na small fragment (tail); the plain tracker\n"
             "then swaps their identities for good.", fontsize=6.2, color=INK2, va="top", linespacing=1.3)
    for k, (name, _) in enumerate(runs[:2]):
        S, f1, sw = status[name]
        ax = fig.add_axes([0.33, 0.83 - k * 0.15, 0.66, 0.095])
        timeline(ax, S, f"{name}:  IDF1 {f1:.2f}", show_x=(k == 1))
        ax.axvline(f_swap / 60, color=INK, lw=0.6, ls=(0, (2, 2)))
    # (b) identity recovery
    ax = fig.add_axes([0.05, 0.36, 0.22, 0.17])
    groups = ["ZebraFish-02", "ZebraFish-04"]
    vals = {"size cue": [0.756, 0.812], "+ recovery, offline": [0.825, 0.988], "+ recovery, live (2 s lag)": [0.810, 0.924]}
    for k, (name, v) in enumerate(vals.items()):
        x = np.arange(2) + (k - 1) * 0.27
        ax.bar(x, v, width=0.25, color=[BLUE["250"], BLUE["550"], BLUE["400"]][k], label=name)
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 0.015, f"{vv:.2f}"[1:], ha="center", fontsize=5.3, color=INK2)
    ax.set_xticks(range(2)); ax.set_xticklabels(groups); ax.set_ylim(0.5, 1.05); ax.set_ylabel("IDF1")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.0), frameon=False, handlelength=1, fontsize=5.8, ncol=1)
    label(ax, "b", -0.22, 1.33)
    S, f1, sw = status[runs[2][0]]
    ax = fig.add_axes([0.33, 0.40, 0.66, 0.095]); timeline(ax, S, f"{runs[2][0]}:  IDF1 {f1:.2f}")
    # (c) identity network
    ax = fig.add_axes([0.05, 0.08, 0.22, 0.17])
    names = ["top view", "+ network,\noffline", "+ network,\nlive"]
    v = [0.678, 0.986, 0.90]
    ax.bar(range(3), v, width=0.55, color=[BLUE["250"], BLUE["550"], BLUE["400"]])
    for xx, vv in enumerate(v):
        ax.text(xx, vv + 0.015, f"{vv:.2f}"[1:], ha="center", fontsize=5.3, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=5.8); ax.set_ylim(0.5, 1.05); ax.set_ylabel("IDF1, ZebraFish-04")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    label(ax, "c", -0.22, 1.12)
    S, f1, sw = status[runs[3][0]]
    ax = fig.add_axes([0.33, 0.12, 0.66, 0.095]); timeline(ax, S, f"{runs[3][0]}:  IDF1 {f1:.2f}")
    fig.text(0.33, -0.005, "Identity network on ZebraFish-04: 97% of single frames and 25 of 25 track segments identified correctly. "
             "On ZebraFish-01 and -02, its self-check\nfails and SwisTrack falls back to hand-crafted features.",
             fontsize=6.0, color=INK2, va="top")
    save(fig, "fig4")


# ---------------------------------------------------------------------------------------------------- Figure 5
DEER = os.path.join(BENCH, "deerexp", "test", "deer_1")


def load_boxes(path):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        d[int(float(r["frame"]))][r["id"]] = tuple(float(r[k]) for k in ("x", "y", "w", "h"))
    return d


def box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def identity_status_boxes(gt_path, hyp_path, min_iou=0.5):
    """Per ground-truth animal and frame: 1 correct identity, 2 wrong identity, 0 missed, -1 absent (IDF1 mapping)."""
    gt, hy = load_boxes(gt_path), load_boxes(hyp_path)
    frames = list(range(min(gt), max(gt) + 1))
    gids = sorted({g for f in gt for g in gt[f]}, key=lambda s: int(s))
    match = {}
    for f in frames:
        g, h = list(gt.get(f, {}).items()), list(hy.get(f, {}).items())
        if not g or not h:
            continue
        C = np.array([[1 - box_iou(a, b) for _, b in h] for _, a in g])
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] <= 1 - min_iou:
                match[(f, g[i][0])] = h[j][0]
    hids = sorted(set(match.values()))
    M = np.zeros((len(gids), len(hids)))
    for (f, g), h in match.items():
        M[gids.index(g), hids.index(h)] += 1
    r, c = linear_sum_assignment(-M)
    mapping = {gids[i]: hids[j] for i, j in zip(r, c)}
    S = -np.ones((len(gids), len(frames)), int)
    for k, f in enumerate(frames):
        for i, g in enumerate(gids):
            if g in gt.get(f, {}):
                S[i, k] = 0 if (f, g) not in match else (1 if match[(f, g)] == mapping.get(g) else 2)
    return S


def deer_timeline(ax, S, title, show_x):
    from matplotlib.colors import ListedColormap
    ax.imshow(S, aspect="auto", interpolation="nearest", cmap=ListedColormap(["white", "#d9d8d3", BLUE["450"], ORANGE]),
              vmin=-1, vmax=2, extent=(0, S.shape[1] / 30, S.shape[0] + 0.5, 0.5))
    for i in range(1, S.shape[0]):
        ax.axhline(i + 0.5, color="white", lw=1.0)
    ax.set_yticks([1, S.shape[0]]); ax.set_yticklabels(["deer 1", f"deer {S.shape[0]}"], fontsize=5.5)
    ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=6.5, color=INK, pad=2)
    if show_x:
        ax.set_xlabel("time (s)")
    else:
        ax.set_xticklabels([])


def deer_results():
    """HOTA per deer video: SwisTrack without and with camera-motion compensation, and BoT-SORT."""
    out = []
    test = {k: json.load(open(os.path.join(BENCH, "atwork", f"results_test_{k}.json"))) for k in ("swistrack", "cmc")}
    train = {k: json.load(open(os.path.join(BENCH, "deertrain", f"results_train_{k}.json"))) for k in ("swistrack", "cmc")}
    for v in [f"deer_{i}" for i in range(1, 8)]:
        src = test if v in test["swistrack"] else train
        out.append((v, src["swistrack"][v]["SwisTrack"]["HOTA"], src["cmc"][v]["SwisTrack"]["HOTA"],
                    src["swistrack"][v]["BoT-SORT (Ultralytics)"]["HOTA"]))
    return out


def figure6():
    commits, cur = [], None
    log = subprocess.run(["git", "-C", REPO, "log", "--reverse", "--no-merges", "--format=@%h|%s", "--numstat", GITLOG_RANGE],
                         capture_output=True, text=True, check=True).stdout
    for line in log.splitlines():
        line = line.rstrip("\n")
        if line.startswith("@"):
            h, s = line[1:].split("|", 1); cur = [h, s, 0, 0]; commits.append(cur)
        elif line.strip():
            a, d, f = line.split("\t")
            if a != "-" and not f.startswith("Doc/media"):
                cur[2] += int(a); cur[3] += int(d)
    added = np.array([c[2] for c in commits]); x = np.arange(1, len(commits) + 1)
    kind = []
    for h, s, a, d in commits:
        sl = s.lower()
        if any(k in sl for k in ("readme", "doc/", "example", "documentation")): kind.append("documentation, examples")
        elif any(k in sl for k in ("benchmark", "swistrack-eval", "synth", "test")): kind.append("evaluation, benchmarks, tests")
        elif any(k in sl for k in ("cmake", "ci", "compile", "include", "opencv", "build", "locate", "graph:", "merge")): kind.append("build, portability")
        else: kind.append("algorithms, components, tools")
    kinds = ["build, portability", "algorithms, components, tools", "evaluation, benchmarks, tests", "documentation, examples"]
    colors = {k: c for k, c in zip(kinds, [GRAY, BLUE["450"], ORANGE, AQUA])}
    H = 7.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.07, 0.585, 0.86, 0.235])
    for k in kinds:
        m = np.array([kk == k for kk in kind])
        ax.bar(x[m], added[m], width=0.8, color=colors[k], label=k)
    ax.set_ylabel("lines added per commit"); ax.set_xlim(0.3, len(x) + 0.7); ax.set_xlabel("commit (in order)", labelpad=1)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(x, np.cumsum(added) / 1000, color=INK, lw=1.2); ax2.set_ylabel("cumulative lines added (thousands)")
    ax2.set_ylim(0, np.cumsum(added)[-1] / 1000 * 1.05)
    requests = [("8128d09", "“bring it up to speed so that it works again on windows, mac, and linux”"),
                ("58f0a1c", "“What is the current best way to do tracking and data association? Make this really good”"),
                ("5e1c40b", "“Can you access any benchmarks … on real, annotated datasets.”"),
                ("8eafea1", "“We will also need a new 3D tracking mode that estimates object depth”"),
                ("d952526", "“Can you also compare with idtracker, not just idtracker.ai?”"),
                ("da8f430", "“what can we possibly improve in Swistrack to improve on ZebraFish-04, what were the failure modes?”"),
                ("8283847", "“how about collecting data for a yolo model fine tune from singulated images?”"),
                ("fb0b8d2", "“Download a couple more benchmarks and run them all”"),
                ("5ab0bed", "“… maybe one of the ones that did not work out very well? We improve it together …”"),
                ("3a342fb", "“why are the zebrafish performing so poorly, I thought these were close …”"),
                ("5e45582", "“try to improve for large groups as well”"),
                ("4b4842a", "“what other options do we have to improve this”")]
    hashes = [c[0] for c in commits]
    requests.sort(key=lambda r: hashes.index(r[0]))
    row_h = 0.168 / H
    for k, (h, text) in enumerate(requests):
        i = hashes.index(h) + 1
        yy = added[i - 1] + 70
        ax.plot(i, yy, "o", ms=8, mfc="white", mec=INK, mew=0.7, zorder=5)
        ax.text(i, yy, str(k + 1), ha="center", va="center", fontsize=5.8, color=INK, zorder=6, fontweight="bold")
        col, row = k % 2, k // 2
        fig.text(0.0 + col * 0.50, 0.998 - row * row_h, f"{k + 1}", fontsize=6.0, fontweight="bold", color=INK, va="top")
        fig.text(0.015 + col * 0.50, 0.998 - row * row_h, text, fontsize=6.0, color=INK, va="top", wrap=False)
    ax.set_ylim(0, 1250)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, ncol=4, handlelength=1, fontsize=6)
    ax2.text(len(x) - 1, np.cumsum(added)[-1] / 1000 * 0.62, f"{np.cumsum(added)[-1]:,} lines\n{len(x)} commits",
             ha="right", va="top", fontsize=6.2, color=INK)
    label(ax, "a", x=-0.05, y=1.07)
    print("fig6a:", len(x), "commits,", int(added.sum()), "lines added (without Doc/media)")

    if os.environ.get("FIG6_TOP_ONLY"):  # the deer data are not available: panel a only, for compositing
        fig.add_axes([0.0, 0.035, 0.98, 0.47]).set_axis_off()
        save(fig, "fig6_top"); return
    # b: deer_1, a frame with tracks (camera-motion compensation), and the camera motion over time
    frame = rgb(os.path.join(BENCH, "deer1_tracks.jpg"))[478:764, 1556:2328]
    axf = fig.add_axes([0.0, 0.315, 0.40, 0.19])
    axf.imshow(frame); axf.set_axis_off()
    axf.text(0.015, 0.97, "deer_1, t = 7.0 s, camera-motion compensation", transform=axf.transAxes, ha="left", va="top",
             fontsize=6, color="white", bbox=dict(fc=INK, ec="none", pad=1.5, alpha=0.75))
    label(axf, "b", x=-0.005, y=1.0)
    motion = np.load(os.path.join(DEER, "camera_motion.npy"))[1:]
    axm = fig.add_axes([0.51, 0.335, 0.47, 0.15])
    t = np.arange(1, len(motion) + 1) / 30
    axm.plot(t, motion, color=BLUE["450"], lw=0.9)
    axm.axhline(np.median(motion), color=INK2, lw=0.6, ls="--")
    axm.text(t[-1], 138, f"dashed: median, {np.median(motion):.0f} px per frame\n(other deer videos: 0.5-6 px per frame)",
             ha="right", va="top", fontsize=5.8, color=INK2)
    axm.set_xlim(0, t[-1]); axm.set_ylim(0, 145); axm.set_xlabel("time (s)", labelpad=1)
    axm.set_ylabel("camera motion\n(px per frame)")
    axm.yaxis.grid(True, color=GRID, lw=0.5); axm.set_axisbelow(True)
    axm.set_title("the camera pans with the running herd (image width 2,560 px)", loc="left", fontsize=6.5, color=INK, pad=2)

    # c: the diagnosis on deer_1 (HOTA), in the order of the investigation
    steps = [("SwisTrack, tuned settings", 0.333, BLUE["450"], None),
             ("fewer duplicate detections", 0.338, BLUE["250"], None),
             ("best of 6 tracker settings", 0.349, BLUE["250"], None),
             ("BoT-SORT", 0.408, GRAY, None),
             ("BoT-SORT without its motion compensation", 0.355, GRAY, "////"),
             ("SwisTrack + camera-motion compensation", 0.390, BLUE["650"], None),
             ("  + size cue off (not kept)", 0.408, BLUE["250"], "////")]
    axc = fig.add_axes([0.255, 0.035, 0.27, 0.21])
    yy = np.arange(len(steps))[::-1]
    for (name, v, c, hatch), y in zip(steps, yy):
        axc.barh(y, v, height=0.68, color=c if not hatch else "white", edgecolor=c, hatch=hatch, lw=0.8)
        axc.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=5.8, color=INK)
    axc.set_yticks(yy); axc.set_yticklabels([s[0] for s in steps], fontsize=6)
    axc.tick_params(axis="y", length=0)
    axc.set_xlim(0.3, 0.43); axc.set_xticks([0.30, 0.35, 0.40]); axc.set_xlabel("HOTA on deer_1")
    axc.xaxis.grid(True, color=GRID, lw=0.5); axc.set_axisbelow(True)
    label(axc, "c", x=-0.93, y=1.0)

    # d: all deer videos of AnimalTrack, without and with camera-motion compensation
    res = deer_results()
    axd = fig.add_axes([0.68, 0.035, 0.3, 0.21])
    yy = np.arange(len(res))[::-1]
    for (v, a, b, bo), y in zip(res, yy):
        axd.plot([a, b], [y, y], color=BLUE["250"], lw=1.6, solid_capstyle="round", zorder=1)
        axd.plot(bo, y, "|", color=INK2, ms=7, mew=1.2, zorder=2)
        axd.plot(a, y, "o", ms=4.5, mfc="white", mec=BLUE["450"], mew=1.0, zorder=3)
        axd.plot(b, y, "o", ms=4.5, color=BLUE["650"], zorder=4)
    axd.set_yticks(yy); axd.set_yticklabels([v.replace("_", " ") + ("" if i < 3 else "*") for i, (v, *_r) in enumerate(res)], fontsize=6)
    axd.tick_params(axis="y", length=0)
    axd.set_xlim(0.25, 0.9); axd.set_xlabel("HOTA")
    axd.xaxis.grid(True, color=GRID, lw=0.5); axd.set_axisbelow(True)
    from matplotlib.lines import Line2D
    axd.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE["450"], ms=4.5, label="SwisTrack"),
                        Line2D([], [], marker="o", ls="", color=BLUE["650"], ms=4.5, label="+ compensation"),
                        Line2D([], [], marker="|", ls="", color=INK2, ms=7, mew=1.2, label="BoT-SORT")],
               loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, handlelength=0.8, fontsize=6, columnspacing=0.8)
    label(axd, "d", x=-0.2, y=1.0)
    save(fig, "fig6")

# ---------------------------------------------------------------------------------------------------- Figure 5
IDT_PAPER = os.path.join(RESULTS, "torrents2026_fig1_data1.tsv")
SPECIES = [("drosophila", "flies"), ("mice", "mice"), ("zebrafish", "zebrafish")]


def idt_paper():
    """Median IDF1 with crossings (%) and tracking time (s) per video and software, from Torrents et al. (2026), Figure 1-source data 1."""
    def seconds(t):
        days = 0
        if "day" in t:
            d, t = t.split(",")
            days = int(d.split()[0])
            t = t.strip()
            if t.endswith("h"):
                return days * 86400 + int(t[:-1]) * 3600
        h, m, sec = (int(x) for x in t.split(":"))
        return days * 86400 + h * 3600 + m * 60 + sec
    out, sheet = {}, None
    for line in open(IDT_PAPER):
        c = line.rstrip("\n").split("\t")
        if c[0].startswith("=== sheet"):
            sheet = c[0][len("=== sheet "):]
            out[sheet] = {}
        elif sheet and c[0] and c[0] != "Name":
            # versions 4 and 5: 10 columns (without crossings, with crossings, time); version 6 and TRex: 3 columns
            idf1, t = (c[4], c[7]) if len(c) >= 10 else (c[1], c[2])
            out[sheet][c[0]] = (float(idf1), seconds(t))
    return out


def idt_handcrafted(r):
    """The identity network where it passed its self-check, otherwise identity recovery from hand-crafted features"""
    return r["SwisTrack + identity network"] if "SwisTrack + identity network" in r else r["SwisTrack + identity recovery"]


def idt_final(r):
    """Contrastive identity learning (global assignment or identity recovery, chosen by its self-check)"""
    for k in r:
        if k.startswith("SwisTrack + contrastive identity"): return r[k]
    return idt_handcrafted(r)


def idt_swistrack_times(ours):
    """Tracking time and identity stage: the fastest of three runs each (the laptop was not always idle)"""
    second = json.load(open(os.path.join(RESULTS, "idtrackerai_first_segment_before_contrastive.json")))
    plain, final = {}, {}
    for n, r in ours.items():
        t = min(r["SwisTrack"]["seconds"], r["SwisTrack (rerun)"]["seconds"], second[n]["SwisTrack"]["seconds"])
        plain[n] = t
        final[n] = t + idt_final(r)["stage"]
    return plain, final


def figure5():
    ours = json.load(open(os.path.join(RESULTS, "idtrackerai_first_segment.json")))
    paper = idt_paper()
    v6, trex = paper["idtracker.ai version 6"], paper["trex"]
    names = []
    for prefix, _ in SPECIES:
        group = sorted((n for n in ours if n.startswith(prefix) and n in v6), key=lambda n: (ours[n]["info"]["animals"], n))
        names.append(group)
    order = [n for g in names for n in g]
    x = {n: i + 1.0 * k for k, g in enumerate(names) for i, n in enumerate(g, start=sum(len(h) for h in names[:k]))}

    best_swistrack = idt_final
    duration = lambda n: ours[n]["info"]["frames"] / ours[n]["info"]["fps"]
    plain_s, final_s = idt_swistrack_times(ours)
    series = [("SwisTrack, motion only (live)", lambda n: ours[n]["SwisTrack"]["IDF1"] * 100, dict(marker="o", mfc="white", mec=BLUE["450"], mew=1.0, ms=4)),
              ("SwisTrack, contrastive identity", lambda n: best_swistrack(ours[n])["IDF1"] * 100, dict(marker="o", color=BLUE["650"], ms=4)),
              ("idtracker.ai 6", lambda n: v6[n][0], dict(marker="D", color=AQUA, ms=3.3)),
              ("TRex", lambda n: trex[n][0], dict(marker="s", color="#eda100", ms=3.3))]
    # The same pipeline, frozen, on a segment from the middle of each video that was not used in development
    later = json.load(open(os.path.join(RESULTS, "idtrackerai_middle_segment.json")))
    series.insert(2, ("SwisTrack, contrastive identity, middle segment (held out)", lambda n: best_swistrack(later[n])["IDF1"] * 100,
                      dict(marker="^", mfc=ORANGE, mec="white", mew=0.4, ms=4.6)))
    fig = plt.figure(figsize=(W, 4.6))
    ax = fig.add_axes([0.08, 0.53, 0.91, 0.38])
    floor = 0.01
    for label_text, f, style in series:
        xs = [x[n] + (0.3 if "held out" in label_text else 0) for n in order]
        ys = [max(100 - f(n), floor) for n in order]
        ax.plot(xs, ys, ls="", label=label_text, zorder=3, **style)
    ax.set_yscale("log"); ax.set_ylim(0.007, 80)
    ax.set_yticks([0.01, 0.1, 1, 10, 50]); ax.set_yticklabels(["≤0.01", "0.1", "1", "10", "50"])
    ax.set_ylabel("identity error, 100 − IDF1 (%)")
    ax.set_xticks([x[n] for n in order]); ax.set_xticklabels([n.split("_", 1)[1].replace("_", " ") for n in order], fontsize=5.5)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    for (prefix, title), g in zip(SPECIES, names):
        ax.text((x[g[0]] + x[g[-1]]) / 2, -0.17, title + " (number of animals, replicate)", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.5, color=INK)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1, columnspacing=1.2)
    label(ax, "a", -0.05, 1.16)

    ax = fig.add_axes([0.08, 0.10, 0.91, 0.26])
    for label_text, f, style in [("SwisTrack, motion only", lambda n: plain_s[n] / duration(n), dict(marker="o", mfc="white", mec=BLUE["450"], mew=1.0, ms=4)),
                                 ("SwisTrack, contrastive identity (Apple M4 Pro laptop)", lambda n: final_s[n] / duration(n), dict(marker="o", color=BLUE["650"], ms=4)),
                                 ("idtracker.ai 6 (RTX 4090 workstation)", lambda n: v6[n][1] / 600, dict(marker="D", color=AQUA, ms=3.3)),
                                 ("TRex (RTX 4090 workstation)", lambda n: trex[n][1] / 600, dict(marker="s", color="#eda100", ms=3.3))]:
        ax.plot([x[n] for n in order], [f(n) for n in order], ls="", label=label_text, zorder=3, **style)
    ax.axhline(1, color=INK2, lw=0.7, ls="--", zorder=1)
    ax.text(x[order[-1]] + 0.6, 1, "real time", fontsize=6, color=INK2, va="bottom", ha="right")
    ax.set_yscale("log"); ax.set_ylim(0.05, 30)
    ax.set_yticks([0.1, 1, 10]); ax.set_yticklabels(["0.1", "1", "10"])
    ax.set_ylabel("processing time /\nvideo duration")
    ax.set_xticks([x[n] for n in order]); ax.set_xticklabels([n.split("_", 1)[1].replace("_", " ") for n in order], fontsize=5.5)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1, columnspacing=1.2)
    label(ax, "b", -0.05, 1.2)
    save(fig, "fig5")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=BENCH); p.add_argument("--out", default=OUT)
    p.add_argument("figures", nargs="*", default=["1", "2", "3", "4", "5", "6"])
    a = p.parse_args()
    BENCH, OUT = a.data, a.out
    ZEF, DEER = os.path.join(BENCH, "zefrun"), os.path.join(BENCH, "deerexp", "test", "deer_1")
    os.makedirs(OUT, exist_ok=True)
    for w in a.figures:
        globals()["figure" + w]()
