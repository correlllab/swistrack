"""Learns the animals' appearance by contrastive learning, for identity recovery in groups (as idtracker.ai 6 does).

train_identity.py needs a run of frames in which all N animals are alone, which large groups rarely have. This tool
needs none. Its training data are crops of animals that are alone (no other track within --distance, blob not split),
rotated so that the animal points to the right, grouped into tracklets: runs of consecutive frames in which a track is
alone, which belong to one animal. A small network learns an embedding in which each crop is closer to another crop
of its tracklet (same animal) than to the crops of the other tracklets alone in the same frame (different animals;
InfoNCE loss within each frame). No labels are needed.

The tracklets' mean embeddings are clustered into N identities (k-means), starting from the tracklets alone in the
frame with the most of them, which are certainly different animals. A self-check without ground truth measures how
often two tracklets that are alone in the same frame (different animals) fall into the same cluster, relative to
chance (1/N):
- If this is rare (below --max-conflict), the embedding tells the animals apart, and identities are assigned globally.
  The evidence of each tracklet is smoothed along its track (a track rarely changes animal between two tracklets);
  then each tracklet, most confident first, takes the most likely identity that no coexisting part of another track
  has taken. A tracklet stands for its track up to the frame of closest approach to another track in the gaps before
  and after it, where the tracker most likely swapped animals; a tracklet left over then takes the best identity that
  is free during its own frames. The identities' centres are then re-estimated from the tracklets assigned to them, and the assignment
  repeated (--refine), which corrects clusters that mixed up similar animals. The result is written to --tracks-out.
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
parser.add_argument("--batch", type=int, default=256, help="crops per step (default 256)")
parser.add_argument("--dimension", type=int, default=16, help="embedding dimension (default 16)")
parser.add_argument("--temperature", type=float, default=0.1, help="temperature of the contrastive loss (default 0.1)")
parser.add_argument("--change", type=float, default=1e-3,
                    help="prior probability that a track changes animal between two tracklets, for global assignment (default 1e-3)")
parser.add_argument("--refine", type=int, default=3, help="rounds of global assignment that re-estimate the identities' centres (default 3)")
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
for step in range(args.steps):
    # Each step takes frames, and in each frame up to 16 tracklets that are alone in it (different animals), with two
    # crops of each (same animal). Each crop must pick out its partner among the crops of its frame (InfoNCE).
    index, group = [], []
    while len(index) < args.batch:
        f = pair_frames[random.integers(len(pair_frames))]
        for i in random.choice(in_frame[f], min(len(in_frame[f]), 16), replace=False):
            index += list(random.choice(tracklets[of[i]][3], 2))
            group += [f, f]
    e = net(augment(torch.tensor(normalize(crops[np.array(index)]))[:, None].to(device)))
    group = torch.tensor(group, device=device)
    exclude = (group[:, None] != group[None]) | torch.eye(len(index), dtype=torch.bool, device=device)
    similarity = (e @ e.T / args.temperature).masked_fill(exclude, -1e9)
    loss = F.cross_entropy(similarity, torch.arange(len(index), device=device) ^ 1)  # the partner of crop 2k is 2k + 1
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
# Initial centres: the tracklets alone in the frame with the most of them (certainly different animals), then
# repeatedly the (longer) tracklet farthest from all centres, until there are N
seed_frame = max(in_frame, key=lambda f: (len(in_frame[f]), sum(min(L[of[i]], 50) for i in in_frame[f])))
centres = [mean[of[i]] for i in in_frame[seed_frame]][:N]
candidates = good[L[good] >= np.median(L[good])]
while len(centres) < N:
    centres.append(mean[candidates[((mean[candidates][:, None] - np.array(centres)[None]) ** 2).sum(2).min(1).argmax()]])
kmeans = KMeans(N, init=np.array(centres), n_init=1).fit(mean[good], sample_weight=L[good])
cluster = kmeans.predict(mean)
same = total = 0
for f, crops_alone in in_frame.items():
    cs, n = [cluster[of[i]] for i in crops_alone], len(crops_alone)
    same += sum(c * (c - 1) / 2 for c in collections.Counter(cs).values())
    total += n * (n - 1) / 2
conflict = (same / total) * N if total else 1.0
use_global = conflict < args.max_conflict
print(f"Self-check: tracklets of different animals in the same cluster at {conflict:.3f} x chance "
      f"({'global assignment' if use_global else 'appearance for swistrack-reid'})", flush=True)

# --- Global assignment ---
if use_global and args.tracks_out:
    by_track = collections.defaultdict(list)
    for j, t in enumerate(tracklets): by_track[t[0]].append(j)
    for js in by_track.values(): js.sort(key=lambda j: tracklets[j][1])
    # Each tracklet stands for its track up to the frame of closest approach to another track in the gaps before and
    # after it, where the tracker most likely swapped animals if the track changes animal there
    frames_of, position = collections.defaultdict(list), collections.defaultdict(dict)
    for r in track_rows:
        frames_of[int(r["id"])].append(int(r["frame"]))
        position[int(r["frame"])][int(r["id"])] = (float(r["x"]), float(r["y"]))

    def nearest(t, f):  # distance of track t to the nearest other track in frame f
        p = position[f].get(t)
        q = np.array([v for k, v in position[f].items() if k != t]).reshape(-1, 2)
        return np.hypot(q[:, 0] - p[0], q[:, 1] - p[1]).min() if p is not None and len(q) else np.inf

    span = {}
    for t, js in by_track.items():
        fr = sorted(frames_of[t])
        cut = [fr[0] - 1]  # each tracklet's span ends at a cut
        for a, b in zip(js, js[1:]):
            gap = range(tracklets[a][2] + 1, tracklets[b][1])
            cut.append(gap[int(np.argmin([nearest(t, f) for f in gap]))] if len(gap) else tracklets[a][2])
        cut.append(fr[-1])
        for n, j in enumerate(js): span[j] = (cut[n] + 1, cut[n + 1])
    # Between two tracklets, a track changes animal with probability --change, to any other identity equally likely
    stay, change = np.log(1 - args.change), np.log(args.change / (N - 1))

    def transition(v):  # log sum_k exp(v_k) T(k -> c), for normalized v
        return np.logaddexp(v + stay, np.log(np.maximum(1 - np.exp(v), 1e-300)) + change)

    C = kmeans.cluster_centers_.astype(np.float64)
    for refinement in range(args.refine + 1):
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        evidence = -((E[:, None, :].astype(np.float64) - C[None]) ** 2).sum(2) / 2.5  # log-likelihood of each identity, per crop
        score = np.array([evidence[t[3]].sum(0) for t in tracklets])  # tracklet x identity
        score -= np.logaddexp.reduce(score, axis=1, keepdims=True)
        # Smoothing along each track (forward-backward)
        posterior = score.copy()
        for js in by_track.values():
            forward = [score[js[0]]]
            for j in js[1:]:
                f = transition(forward[-1]) + score[j]
                forward.append(f - np.logaddexp.reduce(f))
            backward = np.zeros(N)
            for n in range(len(js) - 2, -1, -1):
                backward = transition(backward + score[js[n + 1]] - np.logaddexp.reduce(backward + score[js[n + 1]]))
                p = forward[n] + backward
                posterior[js[n]] = p - np.logaddexp.reduce(p)
            posterior[js[-1]] = forward[-1]
        # Each tracklet, most confident first, takes the most likely identity that no coexisting part of another track
        # has taken
        sorted_scores = np.sort(posterior, axis=1)
        identity = np.full(len(tracklets), -1)
        taken = [[] for _ in range(N)]  # spans and tracklets per identity
        for j in np.argsort(-(sorted_scores[:, -1] - sorted_scores[:, -2])):
            lo, hi = span[j]
            for c in np.argsort(-posterior[j]):
                if all(hi < a or lo > b for a, b, _ in taken[c]):
                    identity[j] = c
                    taken[c].append((lo, hi, j))
                    break
        # A tracklet left over takes the most likely identity that no other tracklet has during its own frames
        for j in np.nonzero(identity < 0)[0]:
            for c in np.argsort(-posterior[j]):
                if all(tracklets[k][2] < tracklets[j][1] or tracklets[k][1] > tracklets[j][2] for _, _, k in taken[c]):
                    identity[j] = c
                    taken[c].append((*span[j], j))
                    break
        # The identities' centres are re-estimated from the tracklets assigned to them, which corrects clusters that
        # mixed up similar animals
        for c in range(N):
            if (identity == c).any(): C[c] = np.concatenate([E[tracklets[j][3]] for j in np.nonzero(identity == c)[0]]).mean(0)
    # Where spans of one identity overlap (tracklets left over), each frame goes to the tracklet nearest in time
    owner = {}
    for c in range(N):
        for lo, hi, j in taken[c]:
            for f in range(lo, hi + 1):
                d = max(tracklets[j][1] - f, f - tracklets[j][2], 0)
                if (c, f) not in owner or d < owner[(c, f)][0]: owner[(c, f)] = (d, j)
    assigned = {(tracklets[j][0], f): c for (c, f), (d, j) in owner.items()}
    with open(args.tracks_out, "w") as out:
        out.write("frame,id,x,y,vx,vy\n")
        for r in track_rows:  # frames that no tracklet stands for get a separate identity
            i = assigned.get((int(r["id"]), int(r["frame"])), N + int(r["id"]))
            out.write(f"{r['frame']},{i},{r['x']},{r['y']},{r['vx']},{r['vy']}\n")

report = args.json or ((args.tracks_out or args.particles_out) + ".json")
json.dump({"animals": N, "tracklets": len(tracklets), "crops": len(alone), "conflict": conflict, "maxConflict": args.max_conflict,
           "global": int(use_global), "seconds": time.time() - start}, open(report, "w"), indent=1)
print(f"Done in {time.time() - start:.0f} s: {report}")
