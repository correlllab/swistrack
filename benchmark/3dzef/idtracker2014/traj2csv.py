"""Converts idTracker trajectories.txt (X1 Y1 ProbId1 X2 ...; one row per frame, MATLAB 1-based pixels) to frame,id,x,y."""
import math, sys
rows = [l.split() for l in open(sys.argv[1])][1:]
with open(sys.argv[2], "w") as f:
    f.write("frame,id,x,y\n")
    for k, r in enumerate(rows):
        for i in range(len(r) // 3):
            x, y = float(r[3 * i]), float(r[3 * i + 1])
            if not (math.isnan(x) or math.isnan(y)): f.write(f"{k},{i},{x - 1:.2f},{y - 1:.2f}\n")
