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

First minute (or the downloaded part) of each video; IDF1, ID switches and SwisTrack's speed on an Apple M4 Pro laptop:

| Video | Animals | Frames | idtracker.ai 5 | idtracker.ai 5 (interpolated) | SwisTrack | SwisTrack ID switches | SwisTrack speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| drosophila_10 | 10 | 3599 | 0.999 | 1.000 | 1.000 | 0 | 648 frames/s |
| drosophila_8 | 8 | 330 | 0.999 | 1.000 | 1.000 | 0 | 142 frames/s |
| drosophila_100_1 | 100 | 264 | 0.999 | 1.000 | 0.998 | 1 | 54 frames/s |

Notes:
- The ground truth was made by correcting idtracker.ai 5's output with idtracker.ai's validator, which favors
  idtracker.ai where a position is ambiguous (e.g. during crossings).
- idtracker.ai learned the identities from the whole ten-minute video, whereas SwisTrack only sees the clip. Identity
  errors accumulate over time, so the clips test short-term tracking, not long-term identification.
- The other videos could not be downloaded when these results were made (Google Drive's quota).
