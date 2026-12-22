# Benchmark results behind the SwisTrack article

Per-video results of the idtracker.ai benchmark (`benchmark/idtrackerai`) as reported in the article, with the scripts
that turn them into its table, summary numbers and Fig 5. They let a reader check every number without re-running the
benchmark; to re-run it, follow `benchmark/idtrackerai/README.md`.

| File | Content |
|---|---|
| `idtrackerai_first_segment.json` | First segment of each of the 31 videos (development data): output of `run.py` at commit 4b4842a, with the three seeds of contrastive identity learning |
| `idtrackerai_first_segment_before_contrastive.json` | The same videos before contrastive identity learning was added (used for the motion-tracking times in Fig 5b) |
| `idtrackerai_middle_segment.json` | Held-out test: a segment from the middle of each video, tracked with the code frozen at 4b4842a (`run_heldout.sh`) |
| `idtrackerai_middle_segment_seeds.json` | Held-out test, seeds 1 and 2 of contrastive identity learning (`seeds.py`; seed 0 is in the file above) |
| `torrents2026_fig1_data1.tsv` | Published results of idtracker.ai 4–6 and TRex per video: Figure 1–source data 1 of Torrents, Costa and de Polavieja, eLife 2026 (article 107602, CC BY 4.0), converted from the spreadsheet to text |
| `compare_segments.py` | Table and summary numbers of the held-out test (first versus middle segment) |
| `readme_table.py` | The results table of `benchmark/idtrackerai/README.md` and the summary numbers of the article |

```sh
python benchmark/results/compare_segments.py          # standard library only
python benchmark/results/readme_table.py              # numpy, opencv-python, matplotlib, scipy
python benchmark/figures/figures.py 5                 # Fig 5, into ./figures-out
```

## Format

Each JSON file maps a video name (e.g. `zebrafish_60_1`) to:

- `info`: number of animals, frames in the clip, frame rate, body length in pixels (the match distance), the
  segmentation `prepare.py` chose (`mode`, `threshold`, `minArea`), image size, and for the middle segment the first
  frame of the clip in the full video (`start`).
- One entry per tracker or method, with the metrics of `swistrack-eval --json` (IDF1, IDP, IDR, HOTA, MOTA, identity
  switches, fragmentations, and so on; IDF1 with a match distance of one body length, over all frames):
  `idtracker.ai v5` and `idtracker.ai v5 (interpolated)` (the benchmark's own output for the same frames), `SwisTrack`
  (motion only), `SwisTrack + identity recovery`, `SwisTrack + identity network` (marked `(failed self-check)` where it
  did not pass), and `SwisTrack + contrastive identity (global)` or `(identity recovery)`, whichever its self-check
  chose. `seconds` and `stage` are processing times in seconds on an Apple M4 Pro laptop; `fps` is the tracking speed;
  `seeds` and `globalSeeds` are IDF1 and the chosen method for seeds 0, 1 and 2. `SwisTrack (rerun)` is a second timing
  run of motion tracking.

The seeds file maps `video/seed` to the same metrics, with `stage` (seconds) and `global` (whether global assignment
was chosen).

The track files themselves (about 300 MB compressed for both segments) are too large for the repository.
