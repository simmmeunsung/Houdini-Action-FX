"""Run in a fresh hython session."""
import csv
import math
from pathlib import Path
import hou

root = Path(__file__).resolve().parents[1]
folder = root / 'output' / 'houdini'
folder.mkdir(parents=True, exist_ok=True)
samples = []
for name, tracks in [('swing', ['right']), ('spread', ['left','right']), ('stomp',['impact'])]:
    path = folder / (name+'.csv')
    samples.append(path)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame','track','x','y','z','fps'])
        for track in tracks:
            if track == 'impact':
                writer.writerow([20,track,.15,0,.1,30])
                continue
            for frame in range(1,61):
                t = (frame-1)/59
                x = 1.6*t-.8 if name=='swing' else (.1+.8*t)*(-1 if track=='left' else 1)
                writer.writerow([frame,track,x,1+.42*math.sin(math.pi*t),.2*t,30])

hou.setFps(30)
hou.playbar.setFrameRange(1,180)
hou.playbar.setPlaybackRange(1,180)
obj = hou.node('/obj').createNode('geo','Motion_FX')
source = obj.createNode('python','Read_Guide')
source.addSpareParmTuple(hou.StringParmTemplate('guide','Guide CSV',1,
                         string_type=hou.stringParmType.FileReference))
source.parm('python').set((root/'houdini_sop.py').read_text(encoding='utf-8'))
fx = obj.createNode('python','Energy')
fx.setInput(0,source)
for name, label, value in [('lifetime','Duration (s)',.8),('width','Half width',.023),
                           ('speed','Wave speed',1.8)]:
    fx.addSpareParmTuple(hou.FloatParmTemplate(name,label,1,default_value=(value,),min=.001,
                                              min_is_strict=True))
code = Path(__file__).with_name('energy.py').read_text(encoding='utf-8')
fx.parm('python').set(code + '''
import hou
from collections import defaultdict
node = hou.pwd()
geo = node.geometry()
tracks = defaultdict(list)
for pt in geo.points():
    x,y,z = pt.position()
    dx,dy,reach = pt.attribValue("arm")
    tracks[pt.attribValue("track")].append(dict(x=x,y=y,z=z,frame=pt.attribValue("source_frame"),
                                               fps=pt.attribValue("video_fps"),dx=dx,dy=dy,reach=reach))
geo.clear()
cd = geo.addAttrib(hou.attribType.Point, "Cd", (1.,1.,1.))
now = (hou.frame()-1)/hou.fps()
for strip, color in strips(tracks, now, node.evalParm("lifetime"), node.evalParm("width"), node.evalParm("speed")):
    prev = None
    for pair in strip:
        pts = []
        for pos in pair:
            pt = geo.createPoint()
            pt.setPosition(pos)
            pt.setAttribValue(cd, color)
            pts.append(pt)
        if prev:
            face = geo.createPolygon()
            for pt in [prev[0], pts[0], pts[1], prev[1]]:
                face.addVertex(pt)
        prev = pts
''')
out = fx.createOutputNode('null','OUT_ENERGY')
out.setDisplayFlag(True)
out.setRenderFlag(True)
obj.layoutChildren()
hou.setFrame(34)
for path in samples:
    source.parm('guide').set(path.as_posix())
    geo = out.geometry()
    if geo is None or not geo.primCount():
        raise RuntimeError((path.name,source.errors(),fx.errors(),out.errors()))
    print(path.name, geo.primCount())
guide = '$HIP/spread.csv'
predictions = root/'results/test/predictions.csv'
if predictions.exists():
    with predictions.open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            path = root/'results/guides'/(row['id']+'.csv')
            if path.exists() and len(path.read_text().splitlines())>1:
                guide = '$HIP/../../results/guides/'+path.name
                break
source.parm('guide').set(guide)
source.setCurrent(True,clear_all_selected=True)
ext = {'Apprentice':'hipnc','Education':'hipnc','Indie':'hiplc'}.get(hou.licenseCategory().name(),'hip')
path = folder / ('MotionFX.'+ext)
index = 1
while path.exists():
    index += 1
    path = folder / f'MotionFX_{index}.{ext}'
hou.hipFile.save(str(path))
print(hou.hipFile.path())
