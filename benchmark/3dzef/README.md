# 3D-ZeF benchmark (real zebrafish videos)

Evaluates SwisTrack on the training sequences of [3D-ZeF20](https://motchallenge.net/data/3D-ZeF20/)
(M. Pedersen, J. B. Haurum, S. H. Bengtson, T. B. Moeslund, *3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset*,
CVPR 2020): 2 or 5 zebrafish filmed from the top and from the front at 60 fps, with manually annotated identities and
3D positions.

```sh
pip install numpy opencv-python remotezip      # and ffmpeg
python benchmark/3dzef/fetch.py   /data/3dzef                        # ~11 GB (top and front frames of 4 sequences)
python benchmark/3dzef/prepare.py /data/3dzef /data/3dzef-work
python benchmark/3dzef/run.py     build /data/3dzef-work
```

`fetch.py` downloads only the training sequences from the 14 GB archive. Pass sequence names (e.g. `ZebraFish-02
ZebraFish-03 ZebraFish-04`, ~4 GB) to fetch fewer. `run.py` tracks each sequence with

- the top view only (blob splitting, multi-object tracking with the known number of fish),
- the top view with the apparent-size cue (*Size weight* 0.5),
- both of these with identity recovery (`swistrack-reid` on the particles and tracks),
- with `--identity-python PYTHON` (a Python with torch, onnx and scipy), both of these with identity recovery using an
  identity network trained by `Code/tools/train_identity.py` (if it passes its self-check; otherwise the same as above),
- both views with `swistrack-3d` (if the front view was prepared),

and scores the tracks in the top view (bounding box centers at half resolution, 40 px match threshold, about half a
fish length). The 3D tracks are projected into the top view for this, and are also scored in 3D (head positions, 3 cm).

Notes:
- SwisTrack tracks blob centroids, while 3D-ZeF annotates the head (3D) and a bounding box (top view), hence the
  generous match thresholds.
- The test sequences (ZebraFish-05 to -08) have no public ground truth, and MOTChallenge no longer evaluates
  submissions, so only the training sequences can be scored.
- To compare with [idtracker.ai](https://idtracker.ai), track the same `video.avi` with
  `idtrackerai --track --video_paths video.avi --number_of_animals N --use_bkg true --intensity_ths 40 255 --area_ths 60 100000`
  (the same segmentation as SwisTrack) and convert `trajectories.csv` (columns `time, x1, y1, x2, y2, ...`) to
  `frame,id,x,y`.

## Original idTracker (2014)

[idtracker2014](idtracker2014) runs the original [idTracker](https://github.com/idTracker/idTracker) (MATLAB) in batch
mode under [GNU Octave](https://octave.org). idTracker is free for non-commercial use only and is therefore downloaded,
not included: `setup.py` clones it, makes the changes needed to run it without MATLAB and without a display (video
input, progress bars, `save` file names, 64-bit MEX dimensions) and compiles its MEX files.

```sh
brew install octave            # or apt install octave liboctave-dev
octave-cli --eval "pkg install -forge image"
python benchmark/3dzef/idtracker2014/setup.py /data/idtracker2014
python benchmark/3dzef/idtracker2014/run.py build /data/3dzef-work /data/idtracker2014/work
```

idTracker segments pixels darker than 0.75 times the mean frame intensity (about the SwisTrack segmentation) with
at least 60 pixels, and picks its individual references at random, so its scores vary slightly between runs.
