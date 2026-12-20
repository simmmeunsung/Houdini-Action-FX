"""Render the test predictions with the Houdini guide geometry."""
import csv
import shutil
import subprocess
from collections import defaultdict
import cv2
import numpy as np
from run import ROOT, DATA
from scripts.energy import strips

def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def title(text):
    return text.replace('_',' ').upper()

def skeleton(points):
    frame = np.full((640,360,3), (39,31,25), np.uint8)
    pixels = np.rint(points*[320,-320]+[180,640]).astype(int)
    for chain in [(15,13,11,12,14,16),(11,23,24,12),(23,25,27,31),(24,26,28,32)]:
        for a,b in zip(chain,chain[1:]):
            cv2.line(frame,tuple(pixels[a]),tuple(pixels[b]),(220,190,155),3,cv2.LINE_AA)
        for a in chain:
            cv2.circle(frame,tuple(pixels[a]),5,(255,235,180),-1,cv2.LINE_AA)
    neck = (pixels[11]+pixels[12])//2
    cv2.line(frame,tuple(neck),tuple(pixels[0]),(220,190,155),3)
    cv2.circle(frame,tuple(pixels[0]),14,(255,235,180),2,cv2.LINE_AA)
    return frame


def render(row, index, pipe, baseline):
    key,actual,pred = row['id'],row['actual'],row['prediction']
    tracks = defaultdict(list)
    for v in read(ROOT/'results/guides'/(key+'.csv')):
        tracks[v['track']].append(v)
    extra = ROOT/'output'/(key+'_extended.mp4')
    extended_pose = DATA/'keypoints'/(key+'_fx.npz')
    video = extra if extended_pose.exists() else DATA/'test'/actual/(key+'.mp4')
    cap = cv2.VideoCapture(str(video)) if video.exists() else None
    with np.load(extended_pose if extended_pose.exists() else DATA/'keypoints'/(key+'.npz')) as data:
        screen = data['screen']
        xyz = data['xyz']
    panel = np.full((640,1120,3),(29,21,18),np.uint8)
    accent = (169,229,88) if actual==pred else (88,123,255)
    def label(s,y,size,color=(244,240,235),weight=1):
        cv2.putText(panel,s,(754,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,weight,cv2.LINE_AA)
    label('TEST   /   %02d   /   28'%index,72,.61)
    label('MOTION MLP',181,.55,accent)
    label(title(pred),225,1.,accent,2)
    label(f"{float(row['confidence']):.1%} confidence",262,.6)
    label('GROUND TRUTH',345,.55,(194,176,158))
    label(title(actual),385,.91,weight=2)
    correct = baseline==actual
    old_color = (194,176,158) if correct else (88,123,255)
    label('BASELINE' if correct else 'BASELINE  /  ERROR',466,.55,old_color)
    label(title(baseline),503,.84,old_color,2)
    label(key,592,.54)
    for i in range(len(screen)+24):
        if i < len(screen):
            ok,frame = cap.read() if cap else (True,skeleton(screen[i]))
            if not ok:
                raise RuntimeError(key)
        layer = np.zeros_like(frame)
        for strip,color in strips(tracks,i/30,.8,.023,1.8):
            arr = np.array(strip)
            if 'impact' in tracks:
                hit = tracks['impact'][0]
                t = int(hit['frame'])-1
                side = int(np.argmin(abs(xyz[t,31:33,0]-float(hit['x']))))
                base = screen[t,31+side]
                xy = (arr[:,:,[0,2]]-[float(hit['x']),float(hit['z'])])*[.62,.18]+base
            else:
                xy = arr[:,:,:2]
            pix = np.rint((xy*[320,-320]+[180,640])*16).astype(np.int32)
            tint = tuple(int(c*225) for c in color[::-1])
            for a,b in zip(pix,pix[1:]):
                cv2.fillConvexPoly(layer,np.array([a[0],b[0],b[1],a[1]]),tint,cv2.LINE_AA,4)
        if i>=len(screen):
            layer=cv2.convertScaleAbs(layer,alpha=((len(screen)+23-i)/24)**.7)
        panel[:,:360]=frame
        glow=cv2.GaussianBlur(layer,(21,21),5)
        panel[:,360:720]=cv2.add(cv2.addWeighted(frame,.68,glow,1.5,0),layer)
        panel[635:,:720]=(42,36,32)
        panel[635:,:int(720*(i+1)/(len(screen)+24))]=accent
        pipe.write(panel if isinstance(pipe,cv2.VideoWriter) else panel.tobytes())
    if cap:
        cap.release()

if __name__=='__main__':
    rows=read(ROOT/'results/test/predictions.csv')
    baseline={r['id']:r['prediction'] for r in read(ROOT/'results/baseline_test/predictions.csv')}
    (ROOT/'output').mkdir(exist_ok=True)
    if not shutil.which('ffmpeg'):
        writer = cv2.VideoWriter(str(ROOT/'output/ActionFX.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1120,640))
        if not writer.isOpened():
            raise RuntimeError('Install FFmpeg to encode MP4')
        try:
            for i,row in enumerate(rows,1):
                render(row,i,writer,baseline[row['id']])
        finally:
            writer.release()
        raise SystemExit(0)
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1120x640',
         '-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',
         str(ROOT/'output/ActionFX.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,row in enumerate(rows,1):
            render(row,i,proc.stdin,baseline[row['id']])
    if proc.returncode:
        raise RuntimeError('Encoding failed')
