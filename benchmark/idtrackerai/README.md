# idtracker.ai benchmark (flies, zebrafish and mice with validated identities)

Evaluates SwisTrack on the benchmark of idtracker.ai 6 (J. Torrents, T. Costa, G. G. de Polavieja, *New idtracker.ai:
rethinking multi-animal tracking as a representation learning problem to increase accuracy and reduce tracking times*,
eLife 2025): 33 ten-minute videos of 2 to 100 zebrafish, *Drosophila* or mice in laboratory arenas, with identities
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
of animals, and with identity recovery (`swistrack-reid`), and scores it like the paper: IDF1 with a match distance of
one body length, over all frames including crossings. idtracker.ai's output for the same frames is scored the same way.

## Results

The public repository has ground truth for 31 videos: 29 of the 33 videos of the paper, and zebrafish_2 and
zebrafish_8. SwisTrack tracked the first 1.2 GB of each (914 to 3,599 frames, 36 to 71 s) on an Apple M4 Pro laptop
without a GPU (`run.py ... --identity-python PYTHON`). IDF1 (%) over all frames including crossings, match distance one
body length. "Identity recovery" uses the identity network where it could be trained and passed its self-check
(marked), and hand-crafted features otherwise; ID switches are those of this variant. Speed: motion tracking, the faster
of two runs. idtracker.ai 6 and TRex: medians published for the whole ten-minute videos (IDF1 with crossings; Torrents
et al., Figure 1—source data 1), on a workstation with an RTX 4090 GPU.

| Video | Animals | Frames | SwisTrack, motion only | SwisTrack, identity recovery | ID switches | Speed | idtracker.ai 6 | TRex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drosophila_6 | 6 | 1846 | 99.85 | 99.85 | 0 | 228 frames/s | 99.97 | 99.88 |
| drosophila_8 | 8 | 1143 | 99.96 | 99.96 | 0 | 171 frames/s | 99.96 | 94.68 |
| drosophila_10 | 10 | 3599 | 99.98 | 99.98 | 0 | 528 frames/s | 99.62 | 97.94 |
| drosophila_38 | 38 | 1813 | 95.13 | 95.13 | 8 | 84 frames/s | 99.93 | 99.81 |
| drosophila_59 | 59 | 3599 | 99.98 | 99.98 | 0 | 167 frames/s | 99.92 | 99.82 |
| drosophila_72 | 72 | 1811 | 99.96 | 99.15 | 2 | 68 frames/s | 99.99 | 97.79 |
| drosophila_100_1 | 100 | 1283 | 99.93 | 99.93 | 1 | 69 frames/s | 99.86 | 99.95 |
| drosophila_100_3 | 100 | 1209 | 99.53 | 98.89 | 2 | 74 frames/s | 99.27 | 94.12 |
| mice_2_1 | 2 | 2188 | 99.98 | 99.98 | 0 | 223 frames/s | 99.22 | 98.52 |
| mice_2_2 | 2 | 2188 | 56.11 | 56.11 | 6 | 89 frames/s | 98.68 | 96.38 |
| mice_2_3 | 2 | 2188 | 98.07 | 98.07 | 2 | 108 frames/s | 99.34 | 97.60 |
| mice_2_4 | 2 | 2188 | 99.89 | 99.89 | 0 | 148 frames/s | 99.97 | 95.08 |
| mice_4_1 | 4 | 1036 | 99.90 | 99.90 | 0 | 95 frames/s | 99.80 | 99.58 |
| mice_4_2 | 4 | 1053 | 90.08 | 90.08 | 2 | 74 frames/s | 98.91 | 92.68 |
| zebrafish_2 | 2 | 914 | 99.95 | 99.95 | 0 | 133 frames/s | – | – |
| zebrafish_5 | 5 | 1105 | 99.92 | 99.92 (network) | 0 | 158 frames/s | 99.99 | 100.00 |
| zebrafish_7 | 7 | 1211 | 76.61 | 98.77 | 8 | 166 frames/s | 99.94 | 99.98 |
| zebrafish_8 | 8 | 1101 | 53.17 | 57.58 | 98 | 138 frames/s | – | – |
| zebrafish_10_1 | 10 | 1617 | 99.96 | 99.96 (network) | 0 | 87 frames/s | 100.00 | 99.85 |
| zebrafish_10_2 | 10 | 1654 | 69.97 | 78.00 | 31 | 81 frames/s | 100.00 | 99.97 |
| zebrafish_10_3 | 10 | 1625 | 81.75 | 95.32 | 2 | 87 frames/s | 100.00 | 99.86 |
| zebrafish_10_4 | 10 | 1105 | 99.95 | 99.95 | 0 | 158 frames/s | 100.00 | 100.00 |
| zebrafish_20 | 20 | 1168 | 98.16 | 98.16 | 2 | 150 frames/s | 99.96 | 99.84 |
| zebrafish_60_1 | 60 | 1336 | 94.11 | 98.38 | 12 | 80 frames/s | 99.98 | 99.88 |
| zebrafish_60_2 | 60 | 1716 | 84.10 | 92.75 | 37 | 89 frames/s | 99.99 | 99.52 |
| zebrafish_60_3 | 60 | 1673 | 83.29 | 95.22 | 34 | 88 frames/s | 99.99 | 99.22 |
| zebrafish_80_1 | 80 | 1285 | 84.98 | 84.73 | 61 | 75 frames/s | 99.99 | 99.64 |
| zebrafish_80_2 | 80 | 1671 | 89.09 | 92.72 | 45 | 85 frames/s | 99.99 | 99.69 |
| zebrafish_80_3 | 80 | 1605 | 80.89 | 81.93 | 71 | 78 frames/s | 99.99 | 99.78 |
| zebrafish_100_2 | 100 | 1676 | 90.31 | 79.27 | 83 | 55 frames/s | 99.95 | 97.98 |
| zebrafish_100_3 | 100 | 1586 | 87.83 | 92.36 | 42 | 76 frames/s | 99.98 | 99.29 |

Summary (29 videos of the paper): SwisTrack's median IDF1 is 99.9% on flies, 99.0% on mice and 95.2% on zebrafish,
compared with 99.9%, 99.3% and 99.99% for idtracker.ai 6 and 98.9%, 97.0% and 99.8% for TRex. SwisTrack processes the
videos in 0.12 to 0.94 times their duration on the laptop; idtracker.ai 6 needs 0.14 to 3.8 times and TRex 0.28 to 13
times on the GPU workstation.

Notes:
- The ground truth was made by correcting idtracker.ai 5's output with idtracker.ai's validator, which favors
  idtracker.ai where a position is ambiguous (e.g. during crossings); `run.py` also scores that output on the clips.
- idtracker.ai and TRex learned the identities from the whole ten-minute video, whereas SwisTrack only sees the clip.
  Identity errors of a motion tracker accumulate over time, so the clips favor SwisTrack.
- The identity network needs a run of frames in which all animals are alone; in large groups there is often none.
