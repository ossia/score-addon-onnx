"""Score box continuity on the complete aerial clip. Zero-based 320x180 torso
clicks scaled to 1920x1080; intervening points are linear proxies, not labels.
The small-spectator test applies to *these windows*, not to arbitrary footage.
"""
import csv
import json
import math
import sys
from pathlib import Path


WINDOWS = [
    {880:(172,131), 890:(173,132), 900:(168,126), 905:(169,127),
     910:(174,128), 920:(188,123), 930:(206,122), 940:(225,119),
     948:(242,112), 953:(246,111), 960:(239,111), 980:(246,104),
     1000:(194,112), 1020:(149,107)},
    {1090:(178,76), 1100:(175,70), 1110:(177,62), 1120:(169,59),
     1130:(154,51), 1135:(154,48), 1140:(153,43), 1143:(152,43),
     1146:(149,41), 1150:(154,39), 1155:(166,34), 1160:(173,34),
     1170:(188,36), 1180:(196,37), 1190:(202,41), 1200:(205,36)}]


def measure(rows, marks):
    first, last = min(marks), max(marks)
    out = dict(first=first, last=last, observed=0, contained=0, torso_hits=0,
               predicted=0, blank=0, small=0, longest_small=0, handoffs=0,
               jumps=0, scale_jumps=0, same_id_collapse=0)
    old = None
    run = 0
    for i in range(first, last+1):
        row = rows.get(i)
        if not row:
            old, run = None, 0
            out['blank'] += 1
            continue
        a = max(t for t in marks if t <= i)
        b = min(t for t in marks if t >= i)
        u = (i-a)/max(1, b-a)
        target = [6*((1-u)*p+u*q) for p,q in zip(marks[a], marks[b])]
        x,y,w,h = row['bbox']
        center = x+w/2, y+h/2
        area, ident = w*h, row['track_id']
        if old:
            change = ident != old[2]
            out['handoffs'] += change
            out['jumps'] += math.dist(center, old[0]) > 200
            out['scale_jumps'] += max(area,old[1]) > 2.5*min(area,old[1])
            out['same_id_collapse'] += not change and old[1] > 2.5*area
        old = center, area, ident
        if row['score'] <= 0:
            out['predicted'] += 1
            run = 0
            continue
        out['observed'] += 1
        out['contained'] += x <= target[0] <= x+w and y <= target[1] <= y+h
        k = row['keypoints']
        torso = [sum(k[3*j+t] for j in (5,6,11,12))/4 for t in (0,1)]
        out['torso_hits'] += math.dist(torso, target) <= 120
        # Background figures are ~130-240px high, the performer >300px.
        small = h < 260
        out['small'] += small
        run = run+1 if small else 0
        out['longest_small'] = max(run, out['longest_small'])
    return out


if __name__ == '__main__':
    writer = None
    for file in sys.argv[1:]:
        trace = json.loads(Path(file).read_text())
        assert len(trace['frame_ms']) >= 1201
        rows = {p['image_id']:p for p in trace['results'] if p.get('primary', True)}
        for marks in WINDOWS:
            result = dict(file=Path(file).name, **measure(rows, marks))
            if not writer:
                writer = csv.DictWriter(sys.stdout, result.keys())
                writer.writeheader()
            writer.writerow(result)
