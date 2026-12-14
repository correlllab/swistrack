# AnimalTrack benchmark (animals in the wild, bounding boxes)

Evaluates SwisTrack on [AnimalTrack](https://hengfan2010.github.io/projects/AnimalTrack/) (L. Zhang, J. Gao, Z. Xiao,
H. Fan, *AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild*, IJCV 2023): 58 videos of 10 species (chickens,
deer, dolphins, ducks, geese, horses, penguins, pigs, rabbits, zebras) filmed outdoors with moving cameras, 32 for
training and 26 for testing, with a bounding box and identity for every animal.

```sh
pip install numpy opencv-python ultralytics
# download Whole_AnimalTrack.zip and the splits (videos_train.txt, videos_test.txt) into /data/animaltrack and unzip
python benchmark/animaltrack/prepare.py        /data/animaltrack /data/animaltrack-work
python benchmark/animaltrack/train_detector.py /data/animaltrack-work                     # ~1.5 h on an Apple M4 Pro
python benchmark/animaltrack/run.py            build /data/animaltrack-work --baselines
```

Unlike the laboratory benchmarks, these animals cannot be separated from the background by subtraction, so SwisTrack
needs a detector:

- `prepare.py` writes a training set for a one-class ("animal") YOLO detector from every third frame of the training
  videos, and holds out 4 training videos (chicken_5, horse_4, pig_4, rabbit_3) for validation and tuning.
- `train_detector.py` fine-tunes a COCO-pretrained YOLO11s for 30 epochs and exports it to ONNX for SwisTrack's
  *ObjectDetectionDNN* component.
- `run.py` tracks each test video with *ObjectDetectionDNN* and *MultiObjectTracking*, and, with `--baselines`, with
  the ByteTrack and BoT-SORT trackers of [Ultralytics](https://docs.ultralytics.com/modes/track/) on the same
  detector. It scores all of them with HOTA, MOTA and IDF1 (`swistrack-eval --iou 0.5`), per video and over all test
  videos combined. `--part val` runs the held-out videos instead, and `--tracker KEY=VALUE ...` overrides tracker
  parameters; the defaults in `run.py` were tuned on the held-out videos.

## Results

All 26 test videos combined (13,167 frames), with the same detector (YOLO11s fine-tuned by `train_detector.py`):

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | Frames/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| SwisTrack (*MultiObjectTracking*) | 0.390 | 0.364 | **0.423** | 0.385 | **0.449** | **1418** | 17 |
| ByteTrack (Ultralytics) | 0.368 | 0.391 | 0.354 | 0.378 | 0.420 | 3099 | 28 |
| BoT-SORT (Ultralytics) | **0.398** | **0.413** | 0.394 | **0.401** | 0.447 | 2628 | 24 |

SwisTrack keeps identities best (highest association accuracy AssA and IDF1, about half the ID switches of the
other two) but detects fewer animals (DetA): its tuned settings confirm a track only after 3 confident detections.
BoT-SORT also compensates the camera's motion, which helps with the moving cameras of many of these videos.
By HOTA, SwisTrack is best on 8 of the 26 videos and BoT-SORT on the other 18; by IDF1, 10 and 16.
`run.py` prints the scores of every video.

Notes:
- The detector is the same for all three trackers, so the comparison isolates the tracker. The trackers of the
  AnimalTrack paper used other detectors, so their scores are only roughly comparable: they range from HOTA 30.6
  (FairMOT) to 47.0 (QDTrack, with MOTA 55.7 and IDF1 56.3). A stronger detector (a larger model, or a larger input
  size for the small animals in these videos, most of them 2560×1440 pixels) would likely raise all three trackers here.
- The detector is the main source of errors. On the held-out chicken_5 (6 chickens), for example, every tracker has a
  MOTA below zero: SwisTrack outputs fewer than half as many boxes as there are chickens in the ground truth, and only
  43% of them overlap a chicken by IoU 0.5 or more.
- SwisTrack runs the detector on the CPU through OpenCV, Ultralytics on the GPU (Apple MPS) through PyTorch, so the
  speeds measure the detector backends rather than the trackers.
