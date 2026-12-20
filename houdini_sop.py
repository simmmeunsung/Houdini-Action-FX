"""Paste in a Houdini Python SOP with a File parameter named guide."""
import csv
from collections import defaultdict
import hou

node = hou.pwd()
geo = node.geometry()
geo.clear()
tracks = defaultdict(list)
with open(node.evalParm("guide"), encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        tracks[row["track"]].append(row)

track_attr = geo.addAttrib(hou.attribType.Point, "track", "")
frame_attr = geo.addAttrib(hou.attribType.Point, "source_frame", 0)
age_attr = geo.addAttrib(hou.attribType.Point, "age_seconds", 0.0)
fps_attr = geo.addAttrib(hou.attribType.Point, "video_fps", 0.0)
arm_attr = geo.addAttrib(hou.attribType.Point, "arm", (0.,0.,0.))
now = (hou.frame()-1) / hou.fps()
for track, rows in tracks.items():
    visible = [r for r in rows if (int(r["frame"])-1)/float(r["fps"]) <= now + 1e-6]
    curve = None
    if len(visible) > 1:
        curve = geo.createPolygon()
        curve.setIsClosed(False)
    for row in visible:
        point = geo.createPoint()
        point.setPosition(tuple(float(row[k]) for k in ("x","y","z")))
        point.setAttribValue(track_attr, track)
        point.setAttribValue(frame_attr, int(row["frame"]))
        point.setAttribValue(fps_attr, float(row["fps"]))
        point.setAttribValue(arm_attr, tuple(float(row.get(k) or 0) for k in ('dx','dy','reach')))
        point.setAttribValue(age_attr, max(0., now-(int(row["frame"])-1)/float(row["fps"])))
        if curve is not None:
            curve.addVertex(point)
