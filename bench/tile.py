"""Tile evenly spaced frames from several videos into one labelled sheet.
    python bench/tile.py sheet.jpg label=video.mp4 [label=video.mp4 ...] [--picks 5] [--width 448] [--height 256]"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosmos_stream.video_io import read_video, contact_sheet

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("items", nargs="+")
ap.add_argument("--picks", type=int, default=5); ap.add_argument("--width", type=int, default=448); ap.add_argument("--height", type=int, default=256)
a = ap.parse_args()
rows = []
for it in a.items:
    label, path = it.split("=", 1)
    rows.append((label, read_video(path, a.width, a.height)))
contact_sheet(rows, a.out, picks=a.picks)
print("wrote", a.out)
