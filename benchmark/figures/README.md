# Figures of the SwisTrack article

`figures.py` draws Figs 1–6 of the article (Correll 2026, "SwisTrack: animal tracking software that coding agents
adapt to each laboratory"). It needs Python 3 with numpy, opencv-python, matplotlib and scipy, and a build of
SwisTrack for `swistrack-eval` (`build/`, or set `SWISTRACK_BUILD`).

```sh
python benchmark/figures/figures.py 5                         # Fig 5, from benchmark/results
FIG6_TOP_ONLY=1 python benchmark/figures/figures.py 6         # Fig 6a, from this repository's git history
python benchmark/figures/figures.py --data DIR 1 2 3 4 6      # the rest, from benchmark runs in DIR
```

The PNG files are written to `./figures-out` (`--out` to change). What each figure needs:

| Figure | Content | Input |
|---|---|---|
| 1 | Building blocks, agent workflow, example pipelines | Drawn; panel c: frames of the overview video, `Doc/media/swistrack-overview.mp4` (`DIR/g_14.png`, `g_18.png`, `g_21.png`, `g_25.png`) |
| 2 | Synthetic benchmark and cockroach video | Values from `benchmark/run_benchmark.sh` (written into the script); panel c: a frame of the cockroach example with tracks (`DIR/ba_71.png`) |
| 3, 4 | 3D-ZeF: tracks, identity timelines, identity network | Output of `benchmark/3dzef/run.py` in `DIR/zefrun/ZebraFish-04`, and idtracker.ai 6's tracks in `DIR/idt/ZebraFish-04.csv` |
| 5 | idtracker.ai benchmark: accuracy and speed | `benchmark/results` (in the repository) |
| 6 | Development history (a) and moving-camera deer example (b–d) | a: `git log` of commits e8c143d to a4e028f; b–d: runs of SwisTrack and BoT-SORT on the AnimalTrack deer videos in `DIR/deerexp`, `DIR/atwork` and `DIR/deertrain` (no script in the repository) |

Figs 5 and 6a can be rebuilt from the repository alone and match the article exactly. The inputs of the other panels
were kept in a temporary folder that has since been deleted: re-running `benchmark/3dzef/run.py` recreates the input
of Figs 3 and 4, but the deer runs of Fig 6b–d have no script and would have to be repeated.
