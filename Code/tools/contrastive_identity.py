"""Learns the animals' appearance by contrastive learning, for identity recovery in groups (as idtracker.ai 6 does).

train_identity.py needs a run of frames in which all N animals are alone, which large groups rarely have. This tool
needs none. Its training data are crops of animals that are alone (no other track within --distance, blob not split),
rotated so that the animal points to the right, grouped into tracklets: runs of consecutive frames in which a track is
alone, which belong to one animal. A small network learns an embedding in which two crops of the same tracklet are
close (same animal), and two crops of tracklets that are alone in the same frame are far apart (different animals). No
labels are needed.

The tracklets' mean embeddings are clustered into N identities (k-means). A self-check without ground truth measures
how often two tracklets that are alone in the same frame (different animals) fall into the same cluster, relative to
chance (1/N):
- If this is rare (below --max-conflict), the embedding tells the animals apart, and identities are assigned globally:
  each tracklet, most confident first, takes the most likely identity that no coexisting part of another track has
  taken. The result is written to --tracks-out.
- Otherwise, the embedding is only used as appearance for swistrack-reid (--particles-out), which changes identities
  after encounters only when the appearance clearly favours it.

Input: the video, and the particles (OutputParticlesToFile after MultiObjectTracking, without identity recovery) and
tracks (OutputTracksCSV) of a SwisTrack run. Output: --particles-out (the embedding as appearance, for swistrack-reid),
--tracks-out (tracks with globally assigned identities, if the self-check passes), and --json (the decision).

Usage:
  python contrastive_identity.py VIDEO PARTICLES TRACKS --animals N --distance D --particles-out FILE --tracks-out FILE
Requires: numpy, scipy, scikit-learn, opencv-python, torch
"""
import argparse, collections, csv, json, sys, time
import cv2
import numpy as np

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("video")
parser.add_argument("particles")
parser.add_argument("tracks")
parser.add_argument("--animals", type=int, required=True, help="number of animals")
parser.add_argument("--distance", type=float, default=40, help="animals closer than this are not alone [px] (default 40)")
parser.add_argument("--particles-out", help="particles with the embedding as appearance (for swistrack-reid)")
parser.add_argument("--tracks-out", help="tracks with globally assigned identities (written if the self-check passes)")
parser.add_argument("--json", help="decision and self-check (default: TRACKS_OUT.json or PARTICLES_OUT.json)")
parser.add_argument("--steps", type=int, default=3000, help="training steps (default 3000)")
parser.add_argument("--batch", type=int, default=128, help="pairs of each kind per step (default 128)")
parser.add_argument("--dimension", type=int, default=16, help="embedding dimension (default 16)")
parser.add_argument("--margin", type=float, default=1.0, help="min. distance of different animals in the embedding (default 1)")
parser.add_argument("--min-tracklet", type=int, default=3, help="min. length of the tracklets used for training [frames] (default 3)")
parser.add_argument("--max-conflict", type=float, default=0.05,
                    help="max. rate of different animals in the same cluster, relative to chance, for global assignment (default 0.05)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
N = args.animals
start = time.time()

# --- Animals that are alone (as in train_identity.py) ---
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
col = header.__getitem__
particles = collections.defaultdict(list)
for k, r in enumerate(rows):
    appearance = r[col("Appearance")] if col("Appearance") < len(r) else ""
    particles[int(r[col("Frame number")])].append(dict(row=k, id=int(r[col("ID")]), x=float(r[col("X (image)")]), y=float(r[col("Y (image)")]),
                                                       angle=float(r[col("Orientation")]), appearance=appearance))
track_rows = list(csv.DictReader(open(args.tracks)))
velocity = {(int(r["frame"]), int(r["id"])): (float(r["vx"]), float(r["vy"])) for r in track_rows}
alone = []
for f, ps in particles.items():
    xy = np.array([(p["x"], p["y"]) for p in ps if p["id"] >= 0]).reshape(-1, 2)
    for p in ps:
        if p["id"] < 0 or not p["appearance"]: continue
        if (np.hypot(xy[:, 0] - p["x"], xy[:, 1] - p["y"]) < args.distance).sum() > 1: continue
        v = velocity.get((f, p["id"]), (0.0, 0.0))
        angle = p["angle"] + (np.pi if np.cos(p["angle"]) * v[0] + np.sin(p["angle"]) * v[1] < 0 else 0)
        alone.append((f, p["id"], p["x"], p["y"], angle, p["row"]))
if not alone: sys.exit("No animals alone: check the particles file.")
alone.sort()
length = np.median([float(rows[a[5]][col("Appearance")].split(",")[1]) for a in alone])
w = int(max(16, 8 * round(1.4 * length / 8)))
size = (w, int(max(8, 8 * round(w / 3 / 8))))
scale = max(1.0, 32 / size[1])  # small animals: crops are scaled to a height of at least 32 px (four 2x poolings)
net_size = (int(round(size[0] * scale / 8) * 8), int(round(size[1] * scale / 8) * 8))


def crop(gray, x, y, angle):
    M = cv2.getRotationMatrix2D((float(x), float(y)), float(np.degrees(angle)), 1.0)
    M[0, 2] += size[0] / 2.0 - x
    M[1, 2] += size[1] / 2.0 - y
    c = cv2.warpAffine(gray, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return c if net_size == size else cv2.resize(c, net_size, interpolation=cv2.INTER_LINEAR)


capture = cv2.VideoCapture(args.video)
by_frame = collections.defaultdict(list)
for i, a in enumerate(alone): by_frame[a[0]].append(i)
crops = np.zeros((len(alone), net_size[1], net_size[0]), np.uint8)
f, last = 0, max(by_frame)
while f <= last:
    ok, image = capture.read()
    if not ok: break
    if f in by_frame:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for i in by_frame[f]: crops[i] = crop(gray, *alone[i][2:5])
    f += 1
frame = np.array([a[0] for a in alone]); track = np.array([a[1] for a in alone])

# --- Tracklets: runs of consecutive frames in which a track is alone ---
tracklets = []  # (track, first frame, last frame, crop indices)
for t in np.unique(track):
    idx = np.nonzero(track == t)[0]
    s = 0
    for k in range(1, len(idx) + 1):
        if k == len(idx) or frame[idx[k]] != frame[idx[k - 1]] + 1:
            tracklets.append((int(t), int(frame[idx[s]]), int(frame[idx[k - 1]]), idx[s:k]))
            s = k
of = np.full(len(alone), -1)
for j, t in enumerate(tracklets): of[t[3]] = j
L = np.array([len(t[3]) for t in tracklets])
good = np.nonzero(L >= args.min_tracklet)[0]
in_frame = collections.defaultdict(list)  # frame -> crops of tracklets used for training
for j in good:
    for i in tracklets[j][3]: in_frame[frame[i]].append(i)
pair_frames = [f for f, l in in_frame.items() if len(l) >= 2]
print(f"{len(alone)} crops of animals alone in {len(tracklets)} tracklets, crop size {size[0]} x {size[1]} px", flush=True)
if len(good) < N or not pair_frames: sys.exit("Too few tracklets for training.")

# --- Contrastive training ---
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(args.seed)
random = np.random.default_rng(args.seed)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class EmbeddingNet(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        ch = [1, 16, 32, 64, 64]
        self.convs = nn.Sequential(*[nn.Sequential(nn.Conv2d(ch[i], ch[i + 1], 3, padding=1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(), nn.MaxPool2d(2))
                                     for i in range(4)])
        self.fc = nn.Linear(64, dimension)

    def forward(self, x):  # x: normalized crops (batch, 1, height, width) -> unit vectors
        return F.normalize(self.fc(self.convs(x).mean((2, 3))), dim=1)


def normalize(c):
    c = c.astype(np.float32)
    return (c - c.mean((-2, -1), keepdims=True)) / (c.std((-2, -1), keepdims=True) + 1e-6)


def augment(x):  # as in train_identity.py
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(2), x)
    ang = (torch.rand(n, device=x.device) - 0.5) * 0.35
    shift = (torch.rand(n, 2, device=x.device) - 0.5) * 0.15
    aspect = net_size[0] / net_size[1]
    theta = torch.stack([torch.stack([torch.cos(ang), -torch.sin(ang) / aspect, shift[:, 0]], 1),
                         torch.stack([torch.sin(ang) * aspect, torch.cos(ang), shift[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    return x * (1 + 0.2 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)) + 0.2 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)


net = EmbeddingNet(args.dimension).to(device)
optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=args.steps)
B, weights = args.batch, L[good] / L[good].sum()
for step in range(args.steps):
    # Same animal: two crops of a tracklet (long tracklets more often). Different animals: crops of two tracklets
    # that are alone in the same frame.
    js = random.choice(good, B, p=weights)
    a = [random.choice(tracklets[j][3]) for j in js]
    b = [random.choice(tracklets[j][3]) for j in js]
    na, nb = [], []
    for f in random.choice(pair_frames, B):
        i, k = random.choice(in_frame[f], 2, replace=False)
        na.append(random.choice(tracklets[of[i]][3]))
        nb.append(random.choice(tracklets[of[k]][3]))
    e = net(augment(torch.tensor(normalize(crops[np.array(a + b + na + nb)]))[:, None].to(device)))
    same = (e[:B] - e[B:2 * B]).pow(2).sum(1)
    different = (e[2 * B:3 * B] - e[3 * B:]).pow(2).sum(1).clamp_min(1e-9).sqrt()
    loss = same.mean() + F.relu(args.margin - different).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    schedule.step()
net.eval()
with torch.no_grad():
    E = torch.cat([net(torch.tensor(normalize(crops[i:i + 1024]))[:, None].to(device)).cpu() for i in range(0, len(crops), 1024)]).numpy()
print(f"Trained ({args.steps} steps) in {time.time() - start:.0f} s", flush=True)

if args.particles_out:
    appearance = {alone[i][5]: ",".join(f"{v:.4f}" for v in E[i]) for i in range(len(alone))}
    with open(args.particles_out, "w") as out:
        out.write(header_line)
        for k, r in enumerate(rows):
            r = r + [""] * (len(header) - len(r))
            r[col("Appearance")] = appearance.get(k, "")
            out.write("\t".join(r) + "\n")

# --- Clusters, and the self-check: how often are tracklets alone in the same frame in the same cluster? ---
from sklearn.cluster import KMeans
mean = np.array([E[t[3]].mean(0) for t in tracklets])
mean /= np.linalg.norm(mean, axis=1, keepdims=True)
kmeans = KMeans(N, n_init=10, random_state=args.seed).fit(mean[good], sample_weight=L[good])
cluster = kmeans.predict(mean)
same = total = 0
pairs_by_frame = collections.defaultdict(list)
for i, j in enumerate(of): pairs_by_frame[frame[i]].append(cluster[j])
for f, cs in pairs_by_frame.items():
    n = len(cs)
    same += sum(c * (c - 1) / 2 for c in collections.Counter(cs).values())
    total += n * (n - 1) / 2
conflict = (same / total) * N if total else 1.0
use_global = conflict < args.max_conflict
print(f"Self-check: tracklets of different animals in the same cluster at {conflict:.3f} x chance "
      f"({'global assignment' if use_global else 'appearance for swistrack-reid'})", flush=True)

# --- Global assignment ---
if use_global and args.tracks_out:
    C = kmeans.cluster_centers_ / np.linalg.norm(kmeans.cluster_centers_, axis=1, keepdims=True)
    logits = -((E[:, None, :] - C[None]) ** 2).sum(2) / 0.05
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    score = np.array([logp[t[3]].sum(0) for t in tracklets])  # tracklet x identity
    # each tracklet stands for its track from halfway through the gap before it to halfway through the gap after it
    frames_of = collections.defaultdict(list)
    for r in track_rows: frames_of[int(r["id"])].append(int(r["frame"]))
    by_track = collections.defaultdict(list)
    for j, t in enumerate(tracklets): by_track[t[0]].append(j)
    span = {}
    for t, js in by_track.items():
        js.sort(key=lambda j: tracklets[j][1])
        fr = sorted(frames_of[t])
        for n, j in enumerate(js):
            lo = fr[0] if n == 0 else (tracklets[js[n - 1]][2] + tracklets[j][1]) // 2 + 1
            hi = fr[-1] if n == len(js) - 1 else (tracklets[j][2] + tracklets[js[n + 1]][1]) // 2
            span[j] = (lo, hi)
    sorted_scores = np.sort(score, axis=1)
    identity = np.full(len(tracklets), -1)
    taken = [[] for _ in range(N)]
    for j in np.argsort(-(sorted_scores[:, -1] - sorted_scores[:, -2])):  # most confident first
        lo, hi = span[j]
        for c in np.argsort(-score[j]):
            if all(hi < a or lo > b for a, b in taken[c]):
                identity[j] = c
                taken[c].append((lo, hi))
                break
    assigned = {}
    for j, (lo, hi) in span.items():
        if identity[j] >= 0:
            for f in range(lo, hi + 1): assigned[(tracklets[j][0], f)] = int(identity[j])
    with open(args.tracks_out, "w") as out:
        out.write("frame,id,x,y,vx,vy\n")
        for r in track_rows:  # frames that no tracklet stands for get a separate identity
            i = assigned.get((int(r["id"]), int(r["frame"])), N + int(r["id"]))
            out.write(f"{r['frame']},{i},{r['x']},{r['y']},{r['vx']},{r['vy']}\n")

report = args.json or ((args.tracks_out or args.particles_out) + ".json")
json.dump({"animals": N, "tracklets": len(tracklets), "crops": len(alone), "conflict": conflict, "maxConflict": args.max_conflict,
           "global": int(use_global), "seconds": time.time() - start}, open(report, "w"), indent=1)
print(f"Done in {time.time() - start:.0f} s: {report}")
