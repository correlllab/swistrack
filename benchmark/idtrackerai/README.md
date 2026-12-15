# idtracker.ai benchmark (flies, zebrafish and mice with validated identities)

Evaluates SwisTrack on the benchmark of idtracker.ai 6 (J. Torrents, T. Costa, G. G. de Polavieja, *New idtracker.ai:
rethinking multi-animal tracking as a representation learning problem to increase accuracy and reduce tracking times*,
eLife 2026): 33 ten-minute videos of 2 to 100 zebrafish, *Drosophila* or mice in laboratory arenas, with identities
validated by people. The data are in the public [Google Drive repository](https://idtracker.ai/) linked from the
idtracker.ai web site.

```sh
pip install numpy opencv-python      # and ffmpeg, curl
python benchmark/idtrackerai/fetch.py   /data/idtrackerai --megabytes 1200      # ground truth + first 1.2 GB of each video
python benchmark/idtrackerai/prepare.py /data/idtrackerai /data/idtrackerai-work --frames 3600
python benchmark/idtrackerai/run.py     build /data/idtrackerai-work
```

The videos are 4 to 20 GB each, so `fetch.py` downloads only their first part, and `prepare.py` cuts a clip of at
most `--frames` frames from it. Pass video names (e.g. `drosophila_10 zebrafish_60_1`) to fetch or prepare fewer.
Google Drive limits how often a large file can be downloaded ("Quota exceeded", for up to 24 hours); `fetch.py`
skips blocked files, and running it again later fetches the rest.

`prepare.py` reuses the parameters idtracker.ai used for each video (`session.json`: intensity and area thresholds,
arena, number of animals, body length). It writes the ground truth and idtracker.ai's own output (version 5.2.5,
without and with positions interpolated through crossings) for the frames of the clip, the arena mask and a
background image. idtracker.ai's intensity thresholds have meant different things in its versions (a difference to the
background, or a range of raw intensities), and a median background of a short clip contains animals that rest; so
`prepare.py` tries the possible segmentations on sampled frames and keeps the one whose blob count is closest to the
number of animals.

`run.py` tracks each clip with background subtraction, blob splitting and multi-object tracking with the known number
of animals, and then corrects identities in three ways: identity recovery (`swistrack-reid`) with hand-crafted
appearance features, the identity network (`Code/tools/train_identity.py`, where it can be trained and passes its
self-check), and contrastive identity learning (`Code/tools/contrastive_identity.py`, global assignment or identity
recovery with the learned embedding, chosen by its self-check). It scores each like the paper: IDF1 with a match
distance of one body length, over all frames including crossings. idtracker.ai's output for the same frames is scored
the same way.

## Results

The public repository has ground truth for 31 videos: 29 of the 33 videos of the paper, and zebrafish_2 and zebrafish_8.
SwisTrack tracked the first 1.2 GB of each (914 to 3,599 frames, 36 to 71 s) on an Apple M4 Pro laptop (`run.py ...
--identity-python PYTHON`): motion tracking on the CPU, identity learning on the laptop's integrated GPU (PyTorch, MPS).
IDF1 (%) over all frames including crossings, match distance one body length. "Hand-crafted features or network":
identity recovery with the identity network where it passed its self-check (marked), and hand-crafted features
otherwise. "Contrastive identity": global assignment or identity recovery with the learned embedding, as chosen by the
self-check, with the default seed; "Three seeds": its range over three training runs with different random seeds; its
ID switches (default seed) are shown. Tracking: motion tracking, the fastest of three runs (the laptop was not always
idle). Identity stage: training and assignment of contrastive identity learning, the fastest of three runs.
idtracker.ai 6 and TRex: medians published for the whole ten-minute videos (IDF1 with crossings; Torrents et al.,
Figure 1—source data 1), on a workstation with an RTX 4090 GPU.

| Video | Animals | Frames | Motion only | Hand-crafted features or network | Contrastive identity | Three seeds | ID switches | Tracking | Identity stage | idtracker.ai 6 | TRex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drosophila_6 | 6 | 1846 | 99.85 | 99.85 | 99.85 (global) | 99.85 | 0 | 260 frames/s | 66 s | 99.97 | 99.88 |
| drosophila_8 | 8 | 1143 | 99.96 | 99.96 | 99.96 (global) | 99.96 | 0 | 192 frames/s | 79 s | 99.96 | 94.68 |
| drosophila_10 | 10 | 3599 | 99.98 | 99.98 | 99.98 (global) | 99.98 | 0 | 662 frames/s | 83 s | 99.62 | 97.94 |
| drosophila_38 | 38 | 1813 | 95.13 | 95.13 | 96.36 (global) | 95.89–96.36 | 9 | 106 frames/s | 84 s | 99.93 | 99.81 |
| drosophila_59 | 59 | 3599 | 99.98 | 99.98 | 99.98 (global) | 99.98 | 0 | 236 frames/s | 80 s | 99.92 | 99.82 |
| drosophila_72 | 72 | 1811 | 99.96 | 99.15 | 99.96 (global) | 99.96 | 0 | 85 frames/s | 73 s | 99.99 | 97.79 |
| drosophila_100_1 | 100 | 1283 | 99.93 | 99.93 | 99.93 (recovery) | 99.93 | 1 | 66 frames/s | 76 s | 99.86 | 99.95 |
| drosophila_100_3 | 100 | 1209 | 99.53 | 98.89 | 99.88 (recovery) | 99.88 | 0 | 67 frames/s | 72 s | 99.27 | 94.12 |
| mice_2_1 | 2 | 2188 | 99.98 | 99.98 | 99.98 (global) | 99.98 | 0 | 246 frames/s | 388 s | 99.22 | 98.52 |
| mice_2_2 | 2 | 2188 | 56.11 | 56.11 | 89.34 (global) | 89.22–89.34 | 9 | 96 frames/s | 485 s | 98.68 | 96.38 |
| mice_2_3 | 2 | 2188 | 98.07 | 98.07 | 98.07 (global) | 98.07 | 2 | 115 frames/s | 490 s | 99.34 | 97.60 |
| mice_2_4 | 2 | 2188 | 99.89 | 99.89 | 99.89 (global) | 99.89 | 0 | 159 frames/s | 496 s | 99.97 | 95.08 |
| mice_4_1 | 4 | 1036 | 99.90 | 99.90 | 99.90 (global) | 99.90 | 0 | 105 frames/s | 394 s | 99.80 | 99.58 |
| mice_4_2 | 4 | 1053 | 90.08 | 90.08 | 98.29 (global) | 98.29 | 5 | 79 frames/s | 244 s | 98.91 | 92.68 |
| zebrafish_2 | 2 | 914 | 99.95 | 99.95 | 99.95 (global) | 99.95 | 0 | 149 frames/s | 97 s | – | – |
| zebrafish_5 | 5 | 1105 | 99.92 | 99.92 (network) | 99.92 (global) | 99.92 | 0 | 177 frames/s | 61 s | 99.99 | 100.00 |
| zebrafish_7 | 7 | 1211 | 76.61 | 98.77 | 99.94 (global) | 99.94 | 0 | 183 frames/s | 78 s | 99.94 | 99.98 |
| zebrafish_8 | 8 | 1101 | 53.17 | 57.58 | 91.92 (global) | 91.73–92.16 | 112 | 149 frames/s | 78 s | – | – |
| zebrafish_10_1 | 10 | 1617 | 99.96 | 99.96 (network) | 99.96 (global) | 99.96 | 0 | 115 frames/s | 81 s | 100.00 | 99.85 |
| zebrafish_10_2 | 10 | 1654 | 69.97 | 78.00 | 99.17 (global) | 99.17 | 22 | 111 frames/s | 82 s | 100.00 | 99.97 |
| zebrafish_10_3 | 10 | 1625 | 81.75 | 95.32 | 99.95 (global) | 99.95 | 0 | 116 frames/s | 82 s | 100.00 | 99.86 |
| zebrafish_10_4 | 10 | 1105 | 99.95 | 99.95 | 99.95 (global) | 99.95 | 0 | 175 frames/s | 91 s | 100.00 | 100.00 |
| zebrafish_20 | 20 | 1168 | 98.16 | 98.16 | 99.94 (global) | 99.94 | 0 | 165 frames/s | 83 s | 99.96 | 99.84 |
| zebrafish_60_1 | 60 | 1336 | 94.11 | 98.38 | 99.93 (global) | 99.93 | 3 | 102 frames/s | 70 s | 99.98 | 99.88 |
| zebrafish_60_2 | 60 | 1716 | 84.10 | 92.75 | 99.93 (global) | 99.93 | 5 | 113 frames/s | 72 s | 99.99 | 99.52 |
| zebrafish_60_3 | 60 | 1673 | 83.29 | 95.22 | 99.83 (global) | 99.83 | 7 | 110 frames/s | 82 s | 99.99 | 99.22 |
| zebrafish_80_1 | 80 | 1285 | 84.98 | 84.73 | 99.45 (global) | 99.42–99.46 | 46 | 91 frames/s | 71 s | 99.99 | 99.64 |
| zebrafish_80_2 | 80 | 1671 | 89.09 | 92.72 | 99.90 (global) | 99.85–99.90 | 4 | 106 frames/s | 73 s | 99.99 | 99.69 |
| zebrafish_80_3 | 80 | 1605 | 80.89 | 81.93 | 99.69 (global) | 99.56–99.69 | 29 | 95 frames/s | 74 s | 99.99 | 99.78 |
| zebrafish_100_2 | 100 | 1676 | 90.31 | 79.27 | 99.87 (global) | 99.87–99.89 | 9 | 64 frames/s | 76 s | 99.95 | 97.98 |
| zebrafish_100_3 | 100 | 1586 | 87.83 | 92.36 | 99.69 (global) | 99.64–99.72 | 34 | 94 frames/s | 74 s | 99.98 | 99.29 |

Summary (29 videos of the paper): with contrastive identity learning, SwisTrack's median IDF1 is 99.9% on flies, 99.1%
on mice and 99.9% on zebrafish, compared with 99.9%, 99.3% and 99.99% for idtracker.ai 6 and 98.9%, 97.0% and 99.8% for
TRex (before it: 99.9%, 99.0% and 95.2%). It scores at least 99% on 25 of the 29 videos, including all zebrafish videos
(99.2% to 99.96%; groups of 80 and 100 at 99.5% to 99.9%), and never lowered the IDF1 of the identity correction with
hand-crafted features or the identity network. The hardest remaining videos are one of two mice that cluster (89.3%)
and one of 38 flies (96.4%). Results hardly depend on the random seed: they are identical across three seeds on 22 of
the 29 videos and differ by at most 0.5 points. Motion tracking alone processes the videos in 0.09 to 0.51 times their
duration and works live. Identity learning adds 61 to 97 s per video (4 to 8 minutes for the mice, whose crops are
large), so on these short clips the corrected result takes 1.4 to 11 times the clip's duration; idtracker.ai 6 needs
0.14 to 3.8 times and TRex 0.28 to 13 times the duration of the whole videos on the GPU workstation.

Contrastive identity learning was developed on the zebrafish videos, and its first version was checked on the flies
and mice. The present version (a contrastive loss among all animals alone in a frame, clusters started from the frame
with the most animals alone, global assignment smoothed along tracks and refined) was developed on the large zebrafish
groups; its assignment settings were then adjusted after it introduced identity switches on drosophila_59, and checked
on the mice, which were not used. Its last change, which places an identity change at the frame where two tracks came
closest and assigns tracklets left over, was chosen on all videos with three seeds each: it raised the three zebrafish
videos below 99% to 99.2% to 99.9% and lowered mice_2_2 by 1.0 point (90.33% to 89.34%) and mice_4_2 by 0.3 points.
Compared with the first version, it changed the IDF1 by -0.5 to +17.1 points (mice_4_2: 98.81% to 98.29%;
zebrafish_80_3: 82.57% to 99.69%).

### Held-out test

Because contrastive identity learning was developed on these clips, it was then tested, with the code frozen at commit
4b4842a, on an equally long segment from the middle of each video that had not been used (`fetch_segment.py` downloads
it, `prepare.py --segment` cuts the clip, `seeds.py` runs seeds 1 and 2; `run_heldout.sh` does all steps):

```sh
sh benchmark/idtrackerai/run_heldout.sh build /data/idtrackerai /data/idtrackerai-middle
```

On the 29 videos of the paper, the median IDF1 was 99.8% on flies, 99.7% on mice and 99.9% on zebrafish, and 25 of 29
videos reached 99% or more, as on the first segments (27 of all 31). On two fly videos, contrastive identity learning
lowered the IDF1 below that of motion tracking alone, and its self-check did not detect it: drosophila_59 (99.98% to
97.07%; the global assignment gave five flies two identities each and left five without one) and drosophila_72 (99.94%
to 99.19%; two tracks swapped twice). zebrafish_10_3 (97.5%) kept a swap among three fish. The per-video results of
both segments are in `benchmark/results`; `python benchmark/results/compare_segments.py` prints the comparison.

Notes:
- The ground truth was made by correcting idtracker.ai 5's output with idtracker.ai's validator, which favors
  idtracker.ai where a position is ambiguous (e.g. during crossings); `run.py` also scores that output on the clips.
- idtracker.ai and TRex learned the identities from the whole ten-minute video, whereas SwisTrack only sees the clip.
  Identity errors of a motion tracker accumulate over time, so the clips favor SwisTrack.
- The identity network needs a run of frames in which all animals are alone; in large groups there is often none.
  Contrastive identity learning needs none.
