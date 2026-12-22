# SwisTrack

[![Build](https://github.com/correlllab/swistrack/actions/workflows/build.yml/badge.svg)](https://github.com/correlllab/swistrack/actions/workflows/build.yml)

[![Watch the SwisTrack overview video: 80 zebrafish tracked with motion only, and with identity learning](Doc/media/swistrack-overview.webp)](https://correlllab.github.io/swistrack/#video)

**[Watch the video](https://correlllab.github.io/swistrack/#video)** (6 min) · **[Project page](https://correlllab.github.io/swistrack/)** · **[Paper](https://arxiv.org/abs/2612.21387)**

SwisTrack tracks animals, robots, people and objects in video, from a camera or a recorded file. It is free and open source, and runs on Linux, macOS and Windows.

Tracking problems differ a lot: the animals, the arena, the lighting, the camera, the questions you ask. SwisTrack therefore is a set of building blocks: inputs, background subtraction, detectors (blobs, markers, deep learning), trackers, identity recovery, multi-camera 3D, outputs and evaluation tools. A coding agent (such as Claude Code, Codex or Gemini CLI) can install it, combine and tune the blocks for your data, measure how well it works, and write new blocks when needed.

## Use it with a coding agent

1. **Install.** Point your coding agent to this repository (or a local clone of it) and ask it to build SwisTrack on your computer:

   > Clone https://github.com/correlllab/swistrack and build it on this computer. Follow the instructions for coding agents at the end of its README.

2. **Show it your data and describe your problem.** Give the agent a few short sample videos (a minute is plenty to start) and tell it what you need. Useful details: what you track and how many, whether the number is fixed, whether you need positions only or individual identities over the whole video, whether you track live or offline, your camera setup (top view, several cameras), and what the output should look like. If you have hand-annotated positions for a few seconds of video, share them: the agent can then measure the tracking accuracy.

   > Here are three clips of our zebrafish tank (`data/`), five fish, filmed from above at 60 fps. We need each fish's position and identity over 20-minute trials, as a CSV file per trial. `data/annotated.csv` has hand-annotated positions for clip 1.

3. **Let it figure out the best solution.** The agent assembles a pipeline from SwisTrack's building blocks, runs it on your clips, measures the result (with your annotations, or with checks such as the number of tracks and identity switches), and tunes it. If no building block fits, it can extend SwisTrack: for example a new detector, an output format for your analysis software, or a model trained on your animals.

4. **Share what you built.** If the agent solved a problem that others may have too, ask it to make a pull request to this repository, or to create your own branch or fork:

   > This works well. Make a pull request with the new component, a short description of the problem it solves and the benchmark results.

## Examples and performance

### Cockroaches in an arena

`Examples/leurre` contains a video of 10 cockroaches (900 frames), which often huddle together. The classic pipeline (`leurre.swistrack`, nearest-neighbor tracking) produces 48 track fragments. The modern pipeline (`leurre.modern.swistrack`: blob splitting and multi-object tracking with a known number of animals) tracks all 10 cockroaches in 99.0% of the frames with exactly 10 identities:

```sh
cd Examples/leurre
../../build/SwisTrack-batch leurre.modern.swistrack     # writes testing/track00000000.csv ... (one file per cockroach)
```

### Zebrafish: identities over time (3D-ZeF)

The [3D-ZeF](https://motchallenge.net/data/3D-ZeF20/) benchmark (Pedersen et al., CVPR 2020) has videos of 2 to 5 zebrafish filmed from the top and from the front (60 fps), with manually annotated identities. Identity accuracy (IDF1, 1 = every fish keeps its identity in every frame) on the four training sequences, compared with the original [idTracker](https://github.com/idTracker/idTracker) (Pérez-Escudero et al., Nature Methods 2014) and [idtracker.ai](https://idtracker.ai) 6.0:

| Sequence | Fish | SwisTrack top view | + size cue | + identity recovery | Two cameras (3D) | idTracker (2014) | idtracker.ai |
|---|---:|---:|---:|---:|---:|---:|---:|
| ZebraFish-01 | 2 | 0.761 | **0.777** | **0.777** | – | – | – |
| ZebraFish-02 | 5 | 0.654 | 0.756 | **0.825** | 0.633 | 0.623 | 0.428 |
| ZebraFish-03 | 2 | 0.986 | 0.986 | 0.986 | **1.000** | 0.853 | 0.974 |
| ZebraFish-04 | 5 | 0.678 | 0.812 | 0.988 | 0.897 | 0.915 | **0.992** |

- *+ size cue* uses the apparent size of each fish (closer to the camera looks larger), *+ identity recovery* restores identities swapped during encounters from the fishes' appearance (offline, with `swistrack-reid`), and *Two cameras (3D)* combines the top and front views with `swistrack-3d`.
- Live, identity recovery corrects swaps 2 s after an encounter: 0.810 (ZebraFish-02) and 0.924 (ZebraFish-04).
- An [identity network](#identity-network) trained on the video itself (12 s, no manual labels) brings the plain top view of ZebraFish-04 from 0.678 to 0.986. On the shorter or more crowded sequences it fails its self-check and is not used.
- **Speed** (Apple M4 Pro): SwisTrack tracks about 200 frames per second, live. idTracker needs 30 to 45 s per sequence and idtracker.ai 35 to 67 minutes; both work offline only.
- Scored in the top view at half resolution with a 40 px match threshold (half a fish length). The settings were tuned on these sequences, so they are not independent test data, and a few crossings decide each score. Details and scripts: [benchmark/3dzef](benchmark/3dzef).

### Flies, mice and zebrafish: the idtracker.ai benchmark

The benchmark of [idtracker.ai](https://idtracker.ai) 6 (Torrents et al., eLife 2026) has 33 ten-minute videos of 2 to 100 zebrafish, flies or mice with identities validated by people, scored by IDF1 with a match distance of one body length; 29 of them have public ground truth. On the first 36-71 s of each, with idtracker.ai's own segmentation parameters and [contrastive identity learning](#contrastive-identity-learning-large-groups), SwisTrack's median IDF1 is 99.9% on flies, 99.1% on mice and 99.9% on zebrafish, compared with 99.9%, 99.3% and 99.99% published for idtracker.ai 6 and 98.9%, 97.0% and 99.8% for TRex on the whole videos. All zebrafish videos, including groups of 80 to 100, score 99.2% or more, and results hardly change with the random seed. Motion tracking alone runs in 0.09 to 0.51 times the videos' duration on a laptop CPU; identity learning adds 1 to 1.5 minutes per video on the laptop's GPU (4 to 8 minutes for mice) (idtracker.ai 6: 0.14 to 3.8 times, TRex: 0.28 to 13 times the duration on a workstation with an RTX 4090). Per-video results, details and scripts: [benchmark/idtrackerai](benchmark/idtrackerai).

### Animals in the wild: AnimalTrack

[AnimalTrack](https://hengfan2010.github.io/projects/AnimalTrack/) (Zhang et al., IJCV 2023) has 58 outdoor videos of 10 species with moving cameras, scored with bounding boxes. With a YOLO11s detector fine-tuned on the 32 training videos (*ObjectDetectionDNN*), SwisTrack's *MultiObjectTracking* reaches HOTA 0.390 and IDF1 0.449 on the 26 test videos, against 0.368 and 0.420 for ByteTrack and 0.398 and 0.447 for BoT-SORT (Ultralytics, same detector), with about half their ID switches (1418, against 3099 and 2628). Details and scripts: [benchmark/animaltrack](benchmark/animaltrack).

### Synthetic benchmark

`benchmark/run_benchmark.sh build` renders synthetic videos with exact ground truth (`swistrack-synth`), tracks them and scores the result (`swistrack-eval`). IDF1 and ID switches, mean over 3 seeds of 600 frames:

| Scenario | Nearest neighbor (classic) | Multi-object tracking | + blob splitting (+ known number) |
|---|---:|---:|---:|
| fish (10 animals) | 0.760 (15.3 switches) | 0.976 (3.3) | 0.976 (0.7) |
| crowded (30) | 0.542 (107.3) | 0.747 (39.7) | 0.950 (6.7) |
| occlusion | 0.459 (36.7) | 0.784 (11.3) | 0.946 (2.0) |
| fast maneuvers | 0.484 (39.7) | 0.781 (6.0) | 0.908 (2.0) |
| noise + false positives | 0.680 (19.7) | 0.880 (7.3) | 0.978 (0.0) |

MOTA and HOTA, and the options of the benchmark, are in [benchmark/README.md](benchmark/README.md).

### Robots and people

- **Robots with printed markers** ([Examples/Markers](Examples/Markers)): AprilTag and ArUco markers give each robot a fixed identity and its orientation.
- **People in a street scene** ([Examples/DeepLearning](Examples/DeepLearning)): a YOLOX-Nano detector (ONNX) with multi-object tracking follows pedestrians where background subtraction would not work; about 8 ms per frame on an Apple M-series CPU.

## Instructions for coding agents

This section is written for coding agents that install SwisTrack, adapt it to a user's data, or contribute to it. Ask the user before installing system packages, downloading large files or models, or publishing anything (pushing, pull requests).

### Build

SwisTrack needs a C++17 compiler, [CMake](https://cmake.org) 3.16 or newer, [OpenCV](https://opencv.org) 4 or 5 (with the `dnn` module for deep learning and identity networks) and [wxWidgets](https://wxwidgets.org) 3.0 or newer.

**Ubuntu / Debian / Raspberry Pi OS**

```sh
sudo apt install build-essential cmake libopencv-dev libwxgtk3.2-dev   # libwxgtk3.0-gtk3-dev on older releases
git clone https://github.com/correlllab/swistrack.git
cd swistrack
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

**macOS**

```sh
brew install cmake opencv wxwidgets
git clone https://github.com/correlllab/swistrack.git
cd swistrack
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

On Intel Macs, Homebrew compiles these dependencies from source, which takes hours. Install them prebuilt from [conda-forge](https://conda-forge.org) instead, for example with [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html), and point CMake to them (the rpath lets the programs find the libraries when they run):

```sh
micromamba create -n swistrack -c conda-forge cmake opencv wxwidgets
micromamba activate swistrack
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$CONDA_PREFIX \
      -DCMAKE_BUILD_RPATH=$CONDA_PREFIX/lib -DCMAKE_INSTALL_RPATH=$CONDA_PREFIX/lib
cmake --build build -j
```

**Windows**: Visual Studio 2022 (with "Desktop development with C++") and [vcpkg](https://vcpkg.io). The dependencies are declared in `vcpkg.json` and built during the first configuration (this takes a while):

```bat
git clone https://github.com/correlllab/swistrack.git
cd swistrack
cmake -S . -B build -A x64 -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake
cmake --build build --config Release
```

Verify the build with the unit tests and the end-to-end benchmark test, then with an example:

```sh
ctest --test-dir build                     # add -C Release on Windows
cd Examples/leurre && ../../build/SwisTrack-batch leurre.modern.swistrack
```

The GUI is `build/SwisTrack` (`open build/SwisTrack.app` on macOS, `build\Release\SwisTrack.exe` on Windows). Build options: `SWISTRACK_BUILD_GUI`, `SWISTRACK_BUILD_BATCH`, `SWISTRACK_BUILD_TESTS`, `SWISTRACK_BUILD_BENCHMARK`, `SWISTRACK_BUILD_3D` (all `ON`), `SWISTRACK_WITH_SQLITE3` (`OFF`). `cmake --install build --prefix <folder>` installs the executables with the component descriptions (`Components/`) and `default.swistrack`. SwisTrack looks for these in the working directory, next to the executable, in `SwisTrack.app/Contents/Resources`, in `../share/swistrack` relative to the executable, or in the folder named by `SWISTRACK_HOME`.

### Run a pipeline without the GUI

A pipeline is an XML file (`*.swistrack`) that lists components in order, each with its parameters:

```xml
<?xml version="1.0" encoding="utf-8"?>
<swistrack><components>
  <component type="InputFileAVI"><parameter name="File" value="video.avi"/></component>
  <component type="ConvertInputToGray"/>
  <component type="BackgroundSubtractionGray"><parameter name="BackgroundImage" value="background.png"/><parameter name="Mode" value="SubBackgroundImage"/></component>
  <component type="ThresholdGray"><parameter name="Threshold" value="40"/></component>
  <component type="BlobDetectionSplitting"><parameter name="MinArea" value="60"/></component>
  <component type="MultiObjectTracking"><parameter name="MaxNumberOfTracks" value="5"/><parameter name="FixedNumberOfObjects" value="true"/></component>
  <component type="OutputTracksCSV"><parameter name="File" value="tracks.csv"/></component>
</components></swistrack>
```

`SwisTrack-batch pipeline.swistrack` runs it to the end of the input. Relative input paths are relative to the pipeline file, and outputs go to the run folder `testing/` next to it (for example `testing/tracks.csv` with `frame,id,x,y,vx,vy`). Run it with the component descriptions next to the executable or set `SWISTRACK_HOME=<build folder>`. Every component and parameter, with its range, default and explanation, is described in `SwisTrackEnvironment/Components/<Component>.xml`; unspecified parameters take their defaults. The GUI opens the same files and shows the intermediate images of every component, which helps users check a pipeline.

### Building blocks

| Stage | Components and tools |
|---|---|
| Input | `InputFileAVI` (any video OpenCV reads), `InputCameraUSB`, `InputFileImage` |
| Preprocessing | `ConvertInputToGray`/`Color`, background subtraction with a fixed image (`BackgroundSubtractionGray`/`Color`) or adaptive (`BackgroundModel`: MOG2/KNN, shadows), `ThresholdGray`, masks, crops, morphology |
| Detection | `BlobDetectionSplitting` (splits touching animals, adds appearance features), `BlobDetectionMinMax`, `MarkerDetection` (AprilTag, ArUco), `ObjectDetectionDNN` (YOLOv5/v7/v8/11 and YOLOX in ONNX, optional tiling for small objects), color blob detectors |
| Tracking | `MultiObjectTracking`: Kalman filter, optimal assignment, [ByteTrack](https://arxiv.org/abs/2110.06864) and [OC-SORT](https://arxiv.org/abs/2203.14360) association, known number of objects, apparent-size cue, identity recovery (optionally with an identity network). `NearestNeighborTracking` (classic) |
| Calibration | `CalibrationLinear`, `CalibrationTSAI` (pixels to world coordinates) |
| Output | `OutputTracksCSV`, `OutputParticlesToFile` (detections with track IDs and appearance), `OutputTracksToFiles`, video and image outputs |
| Tools | `swistrack-3d` (multi-camera 3D tracking), `swistrack-reid` (corrects identity swaps in a tracks file), `Code/tools/train_identity.py` (identity network), `Code/tools/contrastive_identity.py` (contrastive identity learning), `swistrack-eval` (MOTA, IDF1, HOTA), `swistrack-synth` (synthetic videos with ground truth) |

### Choosing a solution

- **Detection.** Use background subtraction and thresholding when the camera is fixed and the background is stable (a background image, for example the median of frames, or `BackgroundModel`). Use `ObjectDetectionDNN` with a YOLO model when it is not (moving camera, clutter, changing light); fine-tune a model on the user's animals if a pretrained class does not fit. Use `MarkerDetection` when the objects can carry markers (robots).
- **Touching animals.** Use `BlobDetectionSplitting` (it learns the size of one animal and splits larger blobs).
- **Fixed group size.** Set `MaxNumberOfTracks` to the number of animals and enable `FixedNumberOfObjects`: lost animals are re-identified instead of getting new IDs.
- **Animals at different depths, one top-down camera.** Set `SizeWeight` of `MultiObjectTracking` (0.5 is a good start).
- **Identities over long videos.** Enable `IdentityRecovery` in `MultiObjectTracking` (live, decisions 120 frames after an encounter), or write the particles with `OutputParticlesToFile` after `MultiObjectTracking` and correct the tracks afterwards with `swistrack-reid`. For animals that look alike, learn their appearance with an identity network or, in large groups, with contrastive identity learning (below).
- **Several cameras.** Run one pipeline per camera ending with `OutputParticlesToFile`, calibrate the cameras, and combine them with `swistrack-3d` (below).

#### Identity network

```sh
python Code/tools/train_identity.py video.avi testing/particles.csv testing/tracks.csv --animals 5 \
       --out identity.onnx --particles-out particles_identity.csv
swistrack-reid particles_identity.csv testing/tracks.csv --out tracks_reid.csv
```

It needs Python with `torch`, `onnx`, `scipy` and `opencv-python`, and the particles and tracks of a run without identity recovery. It learns from crops of animals that are alone, rotated to point in their direction of motion, without manual labels: in frames in which all N animals are alone, the N tracks are N different animals. It trains on the longest run of such frames, adds further runs that it labels confidently, and retrains. A self-check on the remaining runs decides whether the network is reliable; if it is not (too few frames with all animals alone, for example in short videos), it is not used. Select `identity.onnx` as `IdentityModel` in `MultiObjectTracking` to use it live.

#### Contrastive identity learning (large groups)

```sh
python Code/tools/contrastive_identity.py video.avi testing/particles.csv testing/tracks.csv --animals 60 --distance 60 \
       --particles-out particles_contrastive.csv --tracks-out tracks_contrastive.csv
# if tracks_contrastive.csv.json says "global": 0:
swistrack-reid particles_contrastive.csv testing/tracks.csv --distance 60 --out tracks_contrastive.csv
```

The identity network needs frames in which all animals are alone, which large groups rarely have. This tool, which needs
`scikit-learn` in addition, does not: like idtracker.ai 6, it learns an embedding of the animals' appearance from
tracklets (runs of frames in which a track is alone, so one animal each), in which each crop is closer to another crop
of its tracklet than to the crops of the other tracklets alone in the same frame (different animals). The tracklets are
clustered into the N animals, starting from the frame with the most animals alone. A self-check without ground truth
measures how often different animals fall into the same cluster. If this is rare, identities are assigned globally
(`--tracks-out`): the evidence is smoothed along each track, each tracklet takes the most likely identity that no
coexisting track has taken, and the clusters are re-estimated from this assignment for a few rounds. Where a track
changes identity between two tracklets, the change is placed where it came closest to another track. Otherwise the
embedding is used as appearance for `swistrack-reid`, which only changes identities after encounters when the appearance
clearly favours it. Training takes 1 to 1.5 minutes (3,000 steps) on a laptop GPU, longer for large crops.

#### Multi-camera 3D tracking

```sh
swistrack-3d --camera top.json top/testing/particles.csv --camera front.json front/testing/particles.csv \
             --objects 5 --volume 0 0 0 29 29 15 --max-ray-gap 2 --measurement-noise 2 --max-distance 5 --out tracks3d.csv
```

A calibration file (JSON or YAML) contains the camera matrix `K`, the lens `distortion`, the `imageScale` of the tracked video relative to the calibration images, and either the pose (`rvec`, `tvec`) or at least 4 `references` (`{"world": [X, Y, Z], "image": [x, y]}`, for example the corners of the tank). Tracks claim the detections near their predicted position in every view, a track hidden in one view is updated from the other, and the remaining detections are paired by the distance between their viewing rays. The output is `frame,id,x,y,z,vx,vy,vz` in world units.

### Measure the result

- **With ground truth** (hand annotations, CSV with `frame,id,x,y` and optionally `z`): `swistrack-eval groundtruth.csv testing/tracks.csv --threshold PIXELS [--json]` reports MOTA, IDF1, HOTA, ID switches, false positives and misses. Choose the threshold to be about half an animal length, and use the same point (center, head) as the annotation.
- **Without ground truth**: check the number of tracks against the known number of animals, the fraction of frames in which every animal is tracked, track fragments, and jumps; look at the tracks overlaid on the video in the GUI together with the user.
- Tune parameters on one clip and check them on another. Report results with the clips and settings used.
- Examples of complete evaluations: `benchmark/run_benchmark.sh` (synthetic), and `benchmark/3dzef`, `benchmark/idtrackerai` and `benchmark/animaltrack` (real videos, comparison with other trackers).

### Extend SwisTrack

- **Repository layout**: `Code/core` (components and GUI-free algorithm classes), `Code/gui` (wxWidgets GUI), `Code/tools` (command line tools), `Code/tests` (unit tests), `SwisTrackEnvironment/Components` (component descriptions), `Examples`, `benchmark`.
- **A new component** consists of `Code/core/Component<Name>.h/.cpp` (derived from `Component`: `OnStart`, `OnReloadConfiguration`, `OnStep`, `OnStepCleanup`, `OnStop`), a registration line in `SwisTrackCore.cpp` (`mAvailableComponents.push_back(...)`), and `SwisTrackEnvironment/Components/<Name>.xml` (name, description, parameters with defaults and help text); the category is set in the constructor (`mCategory`). Components read and write the shared data structures (`mCore->mDataStructureImageGray`, `...Particles`, `...Tracks`).
- **Algorithms** belong in plain C++ classes without GUI or SwisTrack core dependencies (like `MultiObjectTracker`, `BlobSplitter`, `IdentityRecovery`), with a unit test in `Code/tests` registered in `CMakeLists.txt`. Files in `Code/core` are added to the build automatically.
- **Style**: tabs, `#define THISCLASS <Class>` in `.cpp` files, comments that explain why. Keep OpenCV 4 and 5 working (some functions moved between modules in OpenCV 5), and the code portable to Linux, macOS and Windows.
- **Check** with `ctest --test-dir build` and, for tracking changes, a benchmark before and after.

### Contribute

Work on a branch, in small commits with clear messages. Run the tests. Open a pull request (or push to the user's fork or branch) that describes the problem, the solution, and the measured results, with the data used if it can be shared; do not commit large videos or datasets. Continuous integration builds and tests every pull request on Linux, macOS and Windows. Contributions are licensed under the GPL v3.

## History

SwisTrack was originally developed by Nikolaus Correll at EPFL in 2004 and adapted by Thomas Lochmatter in 2006. It was hosted on [SourceForge](https://sourceforge.net/projects/swistrack/) until 2016; the full SVN history is preserved in this repository. In 2022, Thomas Lochmatter ported it to OpenCV 4 in [d28b/swistrack](https://github.com/d28b/swistrack), which this repository is forked from. This fork adds a CMake build, continuous integration for Linux, macOS and Windows, modern multi-object tracking, deep learning detection, identity recovery and multi-camera 3D tracking.

Older documentation: [Wiki](https://github.com/d28b/swistrack/wiki) (SwisTrack 4.2), [SwisTrack Wikibook](https://en.wikibooks.org/wiki/SwisTrack) (original, partly outdated). The legacy Makefiles (`make`, `make osxbundle`) and the Visual Studio solution in `Code/MSVisualStudio` are still included.

## Citation

N. Correll, [From general-purpose software to laboratory-specific methods: coding-agent-assisted animal tracking](https://arxiv.org/abs/2612.21387), arXiv:2612.21387, 2026.

## License

SwisTrack is distributed under the GNU General Public License v3. See [COPYING](COPYING).
