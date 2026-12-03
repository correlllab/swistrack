"""Trains a network that recognizes individual animals, from a SwisTrack run, for identity recovery.

The training data are crops of animals that are alone (no other track nearby, blob not split), rotated so that the
animal points to the right. No manual labels are needed: the tracks between encounters are reliable, and in frames
in which all N animals are alone, the N tracks must be N different animals. The network is first trained on the
longest such run of frames, then labels the tracks of further runs (if it can assign them confidently), and is
retrained with them (as idtracker.ai does).

Input: the video, and the particles (OutputParticlesToFile after MultiObjectTracking, without identity recovery) and
tracks (OutputTracksCSV) of a SwisTrack run. Output: an ONNX model and its description (MODEL.json: crop size), for
MultiObjectTracking (Identity model), and optionally a particles file whose appearance column holds the network's
log-probabilities, for swistrack-reid.

Usage:
  python train_identity.py VIDEO PARTICLES TRACKS --animals N --out identity.onnx [--particles-out FILE]
Requires: numpy, scipy, opencv-python, torch, onnx
"""
import argparse, collections, csv, json, sys, time
import cv2
import numpy as np

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("video")
parser.add_argument("particles")
parser.add_argument("tracks")
parser.add_argument("--animals", type=int, required=True, help="number of animals")
parser.add_argument("--out", default="identity.onnx", help="ONNX model (default: identity.onnx)")
parser.add_argument("--particles-out", help="particles file with the network's log-probabilities as appearance (for swistrack-reid)")
parser.add_argument("--distance", type=float, default=40, help="animals closer than this are not alone [px] (default 40)")
parser.add_argument("--crop", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), help="crop size [px] (default: from the animal length)")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--min-segment", type=int, default=10, help="min. length of a run of frames with all animals alone (default 10)")
parser.add_argument("--confidence", type=float, nargs=2, default=(0.5, 0.2), metavar=("MEAN", "MIN"),
                    help="min. mean and min. probability for accepting the labels of a further run (default 0.5 0.2)")
parser.add_argument("--min-consistency", type=float, default=0.8,
                    help="min. fraction of self-check runs in which the network names N different animals (default 0.8)")
parser.add_argument("--rounds", type=int, default=5, help="max. number of rounds of adding further runs (default 5)")
parser.add_argument("--max-steps", type=int, default=2000, help="max. number of training steps (batches of 64) per training (default 2000)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
N = args.animals


def crop(gray, x, y, angle, size):
    """Crop of size (w, h) centered at (x, y), rotated by angle [rad] so that the animal points to the right.
    MultiObjectTracking (IdentityClassifier::Crop) computes the same crop."""
    w, h = size
    M = cv2.getRotationMatrix2D((float(x), float(y)), float(np.degrees(angle)), 1.0)
    M[0, 2] += w / 2.0 - x
    M[1, 2] += h / 2.0 - y
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def normalize(crops):
    crops = crops.astype(np.float32)
    return (crops - crops.mean((-2, -1), keepdims=True)) / (crops.std((-2, -1), keepdims=True) + 1e-6)


# --- Particles of confirmed tracks, and track velocities (for the head direction) ---
header, header_line, rows = None, "", []
for line in open(args.particles):
    fields = line.rstrip("\r\n").split("\t")
    if line.startswith("%"):
        header = {name.strip("% "): i for i, name in enumerate(fields)}
        header_line = line
        continue
    rows.append(fields)
if header is None or "ID" not in header:
    sys.exit("The particles file has no ID column: use OutputParticlesToFile after MultiObjectTracking.")
col = lambda name: header[name]
particles = collections.defaultdict(list)
for k, r in enumerate(rows):
    appearance = r[col("Appearance")] if col("Appearance") < len(r) else ""
    particles[int(r[col("Frame number")])].append(dict(row=k, id=int(r[col("ID")]), x=float(r[col("X (image)")]), y=float(r[col("Y (image)")]),
                                                       angle=float(r[col("Orientation")]), appearance=appearance))
velocity = {}
for r in csv.DictReader(open(args.tracks)):
    velocity[(int(r["frame"]), int(r["id"]))] = (float(r["vx"]), float(r["vy"]))

# Animals that are alone: tracked, unsplit (appearance available), no other track within the distance
alone = []
for f, ps in particles.items():
    for p in ps:
        if p["id"] < 0 or not p["appearance"]: continue
        if any(q is not p and q["id"] >= 0 and np.hypot(p["x"] - q["x"], p["y"] - q["y"]) < args.distance for q in ps): continue
        v = velocity.get((f, p["id"]), (0.0, 0.0))
        angle = p["angle"] + (np.pi if np.cos(p["angle"]) * v[0] + np.sin(p["angle"]) * v[1] < 0 else 0)
        alone.append((f, p["id"], p["x"], p["y"], angle, p["row"]))
if not alone: sys.exit("No animals alone: check the particles file.")
alone.sort()
if args.crop:
    size = tuple(args.crop)
else:  # 1.4 x the median animal length (appearance: log area, length, width, ...), 3:1, multiples of 8
    length = np.median([float(rows[a[5]][col("Appearance")].split(",")[1]) for a in alone])
    w = int(max(16, 8 * round(1.4 * length / 8)))
    size = (w, int(max(8, 8 * round(w / 3 / 8))))
print(f"{len(alone)} crops of animals alone, crop size {size[0]} x {size[1]} px", flush=True)

# --- Crops from the video ---
capture = cv2.VideoCapture(args.video)
by_frame = collections.defaultdict(list)
for i, a in enumerate(alone): by_frame[a[0]].append(i)
crops = np.zeros((len(alone), size[1], size[0]), np.uint8)
f = 0
last = max(by_frame)
while f <= last:
    ok, image = capture.read()
    if not ok: break
    if f in by_frame:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for i in by_frame[f]: crops[i] = crop(gray, alone[i][2], alone[i][3], alone[i][4], size)
    f += 1
X = normalize(crops)
frame = np.array([a[0] for a in alone]); track = np.array([a[1] for a in alone])

# --- Tracklets (runs of consecutive frames alone) and runs of frames in which all animals are alone ---
tracklets = []
for t in np.unique(track):
    idx = np.nonzero(track == t)[0]
    start = 0
    for k in range(1, len(idx) + 1):
        if k == len(idx) or frame[idx[k]] != frame[idx[k - 1]] + 1:
            tracklets.append((frame[idx[start]], frame[idx[k - 1]], idx[start:k]))
            start = k
count = collections.Counter(frame.tolist())
full = sorted(f for f, c in count.items() if c == N)
segments = []
for f in full:
    if segments and f == segments[-1][1] + 1: segments[-1][1] = f
    else: segments.append([f, f])
segments = [s for s in segments if s[1] - s[0] + 1 >= args.min_segment]
segments.sort(key=lambda s: s[0] - s[1])
if not segments: sys.exit(f"No run of at least {args.min_segment} frames in which all {N} animals are alone.")

# --- Network ---
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class IdentityNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        ch = [1, 16, 32, 64, 64]
        self.convs = nn.Sequential(*[nn.Sequential(nn.Conv2d(ch[i], ch[i + 1], 3, padding=1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(), nn.MaxPool2d(2))
                                     for i in range(4)])
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, n)

    def forward(self, x):  # x: normalized crops (batch, 1, height, width) -> class scores
        return self.fc(self.drop(self.convs(x).mean((2, 3))))


def augment(x):
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5  # mirror across the body axis
    x = torch.where(flip[:, None, None, None], x.flip(2), x)
    ang = (torch.rand(n, device=x.device) - 0.5) * 0.35
    shift = (torch.rand(n, 2, device=x.device) - 0.5) * 0.15
    aspect = size[0] / size[1]
    theta = torch.stack([torch.stack([torch.cos(ang), -torch.sin(ang) / aspect, shift[:, 0]], 1),
                         torch.stack([torch.sin(ang) * aspect, torch.cos(ang), shift[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    return x * (1 + 0.2 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)) + 0.2 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)


def fit(label):
    torch.manual_seed(args.seed)
    net = IdentityNet(N).to(device)
    selected = label >= 0
    Xt, yt = torch.tensor(X[selected])[:, None].to(device), torch.tensor(label[selected]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    steps = min(args.epochs * ((len(Xt) + 63) // 64), args.max_steps)  # bounded training time for long videos
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
    net.train()
    for step in range(steps):
        batch = torch.randint(len(Xt), (64,), device=device)
        loss = F.cross_entropy(net(augment(Xt[batch])), yt[batch], label_smoothing=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    net.eval()
    with torch.no_grad():
        logp = torch.cat([F.log_softmax(net(torch.tensor(X[i:i + 256])[:, None].to(device)), 1).cpu() for i in range(0, len(X), 256)]).numpy()
    return net, logp


def covering(segment):
    return [t for t in tracklets if t[0] <= segment[0] and t[1] >= segment[1]]


start = time.time()
label = np.full(len(alone), -1)
first = covering(segments[0])
for k, t in enumerate(first): label[t[2]] = k
print(f"Training on frames {segments[0][0]}-{segments[0][1]} (all {N} animals alone): {(label >= 0).sum()} crops", flush=True)
net, logp = fit(label)

# Accumulation, in rounds: further runs of frames with all animals alone are labeled by the network if it can assign
# their tracks to the identities confidently (most confident first); then the network is retrained
from scipy.optimize import linear_sum_assignment
for round_ in range(args.rounds):
    candidates = []
    for segment in segments[1:]:
        tl = covering(segment)
        if len(tl) != N or any((label[t[2]] >= 0).any() for t in tl): continue
        P = np.array([np.exp(logp[t[2]]).mean(0) for t in tl])
        rows_, cols_ = linear_sum_assignment(-P)
        confidence = P[rows_, cols_]
        if confidence.mean() > args.confidence[0] and confidence.min() > args.confidence[1]:
            candidates.append((confidence.mean(), [(tl[r], c) for r, c in zip(rows_, cols_)]))
    added = 0
    for _, assignment in sorted(candidates, key=lambda c: -c[0]):
        if any((label[t[2]] >= 0).any() for t, _ in assignment): continue  # shares a track with a run added in this round
        for t, c in assignment: label[t[2]] = c
        added += 1
    print(f"Round {round_ + 1}: {added} further runs labeled, {(label >= 0).sum()} crops", flush=True)
    if added == 0: break
    net, logp = fit(label)
print(f"Trained on {(label >= 0).sum()} crops in {time.time() - start:.0f} s", flush=True)

# Self-check without ground truth: in every run of frames with all animals alone, the N tracks are N different animals,
# so the network should name N different identities. Runs used for training are excluded.
checked = consistent = 0
for segment in segments:
    tl = covering(segment)
    if len(tl) != N or all((label[t[2]] >= 0).all() for t in tl): continue
    checked += 1
    consistent += len(set(int(logp[t[2]].sum(0).argmax()) for t in tl)) == N
consistency = consistent / checked if checked else 0.0
reliable = checked > 0 and consistency >= args.min_consistency
print(f"Self-check: the network names {N} different animals in {consistent} of {checked} runs with all animals alone that it was not trained on", flush=True)
if not reliable:
    print(f"WARNING: the network cannot tell the animals apart reliably (needs {args.min_consistency:.0%}, or more runs with all animals "
          "alone, e.g. a longer video). MultiObjectTracking will not use it, and --particles-out keeps the size, shape and intensity "
          "appearance.", flush=True)

# --- Export ---
net = net.cpu().eval()
torch.onnx.export(net, torch.zeros(1, 1, size[1], size[0]), args.out, input_names=["crop"], output_names=["scores"],
                  dynamic_axes={"crop": {0: "batch"}, "scores": {0: "batch"}}, opset_version=13, dynamo=False)
json.dump({"cropWidth": size[0], "cropHeight": size[1], "animals": N, "distance": args.distance, "consistency": consistency, "checkedRuns": checked,
           "reliable": int(reliable)},
          open(args.out + ".json", "w"), indent=1)
print(f"Model: {args.out} (+ {args.out}.json)")

if args.particles_out:
    appearance = {alone[i][5]: ",".join(f"{v:.4f}" for v in np.maximum(logp[i], -10)) for i in range(len(alone))} if reliable else None
    with open(args.particles_out, "w") as out:
        out.write(header_line)
        for k, r in enumerate(rows):
            r = r + [""] * (len(header) - len(r))
            if appearance is not None: r[col("Appearance")] = appearance.get(k, "")
            out.write("\t".join(r) + "\n")
    print(f"Particles with {'identity log-probabilities' if reliable else 'the original appearance'}: {args.particles_out}")
