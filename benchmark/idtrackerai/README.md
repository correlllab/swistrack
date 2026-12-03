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

The public repository has ground truth for 31 videos: 29 of the 33 videos of the paper, and zebrafish_2 and
zebrafish_8. SwisTrack tracked the first 1.2 GB of each (914 to 3,599 frames, 36 to 71 s) on an Apple M4 Pro laptop
(`run.py ... --identity-python PYTHON`): motion tracking on the CPU, identity learning on the laptop's integrated GPU
(PyTorch, MPS). IDF1 (%) over all frames including crossings, match distance one body length. "Hand-crafted features or
network": identity recovery with the identity network where it passed its self-check (marked), and hand-crafted
features otherwise. "Contrastive identity": global assignment or identity recovery with the learned embedding, as chosen
by the self-check; its ID switches are shown. Tracking: motion tracking, the fastest of three runs (the laptop was not
always idle). Identity stage: training and assignment of contrastive identity learning (mice_4_1 re-timed, as the laptop
slept during the run). idtracker.ai 6 and TRex: medians published for the whole ten-minute videos (IDF1 with crossings;
Torrents et al., Figure 1—source data 1), on a workstation with an RTX 4090 GPU.

| Video | Animals | Frames | Motion only | Hand-crafted features or network | Contrastive identity | ID switches | Tracking | Identity stage | idtracker.ai 6 | TRex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drosophila_6 | 6 | 1846 | 99.85 | 99.85 | 99.81 (global) | 2 | 228 frames/s | 128 s | 99.97 | 99.88 |
| drosophila_8 | 8 | 1143 | 99.96 | 99.96 | 99.96 (global) | 0 | 171 frames/s | 150 s | 99.96 | 94.68 |
| drosophila_10 | 10 | 3599 | 99.98 | 99.98 | 99.98 (recovery) | 0 | 570 frames/s | 161 s | 99.62 | 97.94 |
| drosophila_38 | 38 | 1813 | 95.13 | 95.13 | 95.13 (recovery) | 8 | 84 frames/s | 164 s | 99.93 | 99.81 |
| drosophila_59 | 59 | 3599 | 99.98 | 99.98 | 99.98 (recovery) | 0 | 167 frames/s | 148 s | 99.92 | 99.82 |
| drosophila_72 | 72 | 1811 | 99.96 | 99.15 | 99.96 (recovery) | 0 | 68 frames/s | 136 s | 99.99 | 97.79 |
| drosophila_100_1 | 100 | 1283 | 99.93 | 99.93 | 99.93 (recovery) | 1 | 69 frames/s | 145 s | 99.86 | 99.95 |
| drosophila_100_3 | 100 | 1209 | 99.53 | 98.89 | 99.88 (recovery) | 0 | 74 frames/s | 137 s | 99.27 | 94.12 |
| mice_2_1 | 2 | 2188 | 99.98 | 99.98 | 99.98 (global) | 0 | 223 frames/s | 803 s | 99.22 | 98.52 |
| mice_2_2 | 2 | 2188 | 56.11 | 56.11 | 86.54 (global) | 8 | 89 frames/s | 1006 s | 98.68 | 96.38 |
| mice_2_3 | 2 | 2188 | 98.07 | 98.07 | 98.07 (global) | 2 | 108 frames/s | 948 s | 99.34 | 97.60 |
| mice_2_4 | 2 | 2188 | 99.89 | 99.89 | 99.89 (global) | 0 | 148 frames/s | 969 s | 99.97 | 95.08 |
| mice_4_1 | 4 | 1036 | 99.90 | 99.90 | 99.90 (global) | 0 | 95 frames/s | 779 s | 99.80 | 99.58 |
| mice_4_2 | 4 | 1053 | 90.08 | 90.08 | 98.81 (recovery) | 4 | 79 frames/s | 487 s | 98.91 | 92.68 |
| zebrafish_2 | 2 | 914 | 99.95 | 99.95 | 99.95 (global) | 0 | 147 frames/s | 185 s | – | – |
| zebrafish_5 | 5 | 1105 | 99.92 | 99.92 (network) | 99.92 (global) | 0 | 172 frames/s | 112 s | 99.99 | 100.00 |
| zebrafish_7 | 7 | 1211 | 76.61 | 98.77 | 99.69 (global) | 9 | 181 frames/s | 140 s | 99.94 | 99.98 |
| zebrafish_8 | 8 | 1101 | 53.17 | 57.58 | 87.02 (global) | 141 | 147 frames/s | 143 s | – | – |
| zebrafish_10_1 | 10 | 1617 | 99.96 | 99.96 (network) | 99.91 (global) | 5 | 112 frames/s | 143 s | 100.00 | 99.85 |
| zebrafish_10_2 | 10 | 1654 | 69.97 | 78.00 | 97.76 (global) | 46 | 110 frames/s | 143 s | 100.00 | 99.97 |
| zebrafish_10_3 | 10 | 1625 | 81.75 | 95.32 | 99.78 (global) | 10 | 101 frames/s | 143 s | 100.00 | 99.86 |
| zebrafish_10_4 | 10 | 1105 | 99.95 | 99.95 | 99.95 (global) | 0 | 172 frames/s | 166 s | 100.00 | 100.00 |
| zebrafish_20 | 20 | 1168 | 98.16 | 98.16 | 99.61 (global) | 4 | 161 frames/s | 119 s | 99.96 | 99.84 |
| zebrafish_60_1 | 60 | 1336 | 94.11 | 98.38 | 99.82 (recovery) | 10 | 98 frames/s | 127 s | 99.98 | 99.88 |
| zebrafish_60_2 | 60 | 1716 | 84.10 | 92.75 | 99.18 (recovery) | 18 | 113 frames/s | 127 s | 99.99 | 99.52 |
| zebrafish_60_3 | 60 | 1673 | 83.29 | 95.22 | 99.09 (recovery) | 36 | 109 frames/s | 150 s | 99.99 | 99.22 |
| zebrafish_80_1 | 80 | 1285 | 84.98 | 84.73 | 85.48 (recovery) | 53 | 89 frames/s | 132 s | 99.99 | 99.64 |
| zebrafish_80_2 | 80 | 1671 | 89.09 | 92.72 | 97.32 (recovery) | 30 | 101 frames/s | 128 s | 99.99 | 99.69 |
| zebrafish_80_3 | 80 | 1605 | 80.89 | 81.93 | 82.57 (recovery) | 64 | 91 frames/s | 127 s | 99.99 | 99.78 |
| zebrafish_100_2 | 100 | 1676 | 90.31 | 79.27 | 95.01 (recovery) | 53 | 61 frames/s | 130 s | 99.95 | 97.98 |
| zebrafish_100_3 | 100 | 1586 | 87.83 | 92.36 | 92.71 (recovery) | 40 | 94 frames/s | 127 s | 99.98 | 99.29 |

Summary (29 videos of the paper): with contrastive identity learning, SwisTrack's median IDF1 is 99.9% on flies, 99.4%
on mice and 99.2% on zebrafish, compared with 99.9%, 99.3% and 99.99% for idtracker.ai 6 and 98.9%, 97.0% and 99.8% for
TRex (before it: 99.9%, 99.0% and 95.2%). It scores at least 99% on 19 of the 29 videos and never lowered the IDF1 of the
previous identity correction by more than 0.05 points. Groups of 80 to 100 zebrafish remain hard (82.6% to 97.3%), as
does one video of two mice that cluster (86.5%). Motion tracking alone processes the videos in 0.11 to 0.55 times their
duration and works live. Identity learning adds about 2 minutes per video (13 to 17 minutes for the mice, whose crops
are large), so on these short clips the corrected result takes 2.4 to 23 times the clip's duration; idtracker.ai 6
needs 0.14 to 3.8 times and TRex 0.28 to 13 times the duration of the whole videos on the GPU workstation.

The rule for choosing global assignment (different animals in the same cluster at less than 0.05 times chance) was set
on the zebrafish videos; the flies and mice were not used to develop contrastive identity learning.

Notes:
- The ground truth was made by correcting idtracker.ai 5's output with idtracker.ai's validator, which favors
  idtracker.ai where a position is ambiguous (e.g. during crossings); `run.py` also scores that output on the clips.
- idtracker.ai and TRex learned the identities from the whole ten-minute video, whereas SwisTrack only sees the clip.
  Identity errors of a motion tracker accumulate over time, so the clips favor SwisTrack.
- The identity network needs a run of frames in which all animals are alone; in large groups there is often none.
  Contrastive identity learning needs none.
