from pathlib import Path
import numpy as np
import cv2


def pose_engine():
    import mediapipe as mp
    from mediapipe.python import solution_base
    import os
    import shutil
    import tempfile
    # MediaPipe 0.10 on Windows cannot open its graph under a Korean path.
    source = Path(mp.__file__).parent
    if os.name == 'nt' and not str(source).isascii():
        if hasattr(pose_engine, 'cache'):
            return mp.solutions.pose.Pose(model_complexity=2)
        mp.solutions.pose._download_oss_pose_landmark_model(2)
        cache = tempfile.TemporaryDirectory(prefix='motion_mp_')
        if not cache.name.isascii():
            raise RuntimeError('Install the virtual environment under an ASCII-only path.')
        target = Path(cache.name)/'mediapipe'
        shutil.copytree(source/'modules', target/'modules')
        pose_engine.cache = cache
        solution_base.__file__ = str(target/'python'/'solution_base.py')
    return mp.solutions.pose.Pose(model_complexity=2)


def extract(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows = []
    screen = []
    aspect = cap.get(3)/max(1,cap.get(4))
    try:
        if not cap.isOpened() or not fps > 0:
            raise ValueError(f"Cannot decode {path}")
        with pose_engine() as pose:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                res = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if res.pose_world_landmarks and res.pose_landmarks:
                    rows.append([[p.x, -p.y, p.z] for p in res.pose_world_landmarks.landmark])
                    screen.append([[(p.x-.5)*aspect*2, (1-p.y)*2] for p in res.pose_landmarks.landmark])
                else:
                    rows.append(np.full((33, 3), np.nan))
                    screen.append(np.full((33, 2), np.nan))
    finally:
        cap.release()
    xyz = np.asarray(rows, dtype=np.float32)
    if len(xyz) < 30:
        raise ValueError(f"{path}: at least 30 frames required")
    valid = np.isfinite(xyz).all(axis=(1, 2))
    if valid.mean() < .8:
        raise ValueError(f"{path}: pose detected in {valid.mean():.0%}, check full body visibility")
    for col in xyz.reshape(len(rows), -1).T:
        col[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), col[valid])
    screen = np.asarray(screen,dtype=np.float32)
    for col in screen.reshape(len(rows), -1).T:
        col[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), col[valid])
    return dict(xyz=xyz, fps=fps, valid=valid, screen=screen)


def ground(x):
    x = x.copy()
    x[:, :, 1] -= x[:, [31, 32], 1].min(1, keepdims=True)
    x[:, :, 1] = x[:, :, 1].clip(min=0)
    return x


def guides(x, label, screen=None):
    # Stable body-relative reference, positive Y up, camera depth reversed.
    x = ground(x)
    x[:, :, 2] *= -1
    smooth = np.pad(x, ((2, 2), (0, 0), (0, 0)), mode='edge')
    x = sum(smooth[i:i+len(x)] for i in range(5)) / 5
    if label == 'foot_stomp':
        feet = x[:, [31, 32], 1]
        side = int(feet.max(0).argmax())
        peak = int(feet[:, side].argmax())
        low = np.flatnonzero(feet[peak:, side] <= .035)
        if not len(low) or feet[peak, side] < .06:
            if screen is None:
                return []
            # Relative ankle lift removes common vertical camera motion.
            delta = screen[:,27,1]-screen[:,28,1]
            lift = delta-np.median(delta[:5])
            peak = int(np.argmax(abs(lift)))
            side = int(lift[peak]<0)
            if abs(lift[peak]) < .025:
                return []
            landing = np.flatnonzero(lift[peak:]/lift[peak] < .25)
            if not len(landing):
                return []
            frame = peak + int(landing[0])
        else:
            frame = peak + int(low[0])
        a, _, b = x[frame, 31 + side]
        return [(frame+1, 'impact', a, 0, b)]
    wrists = [15, 16]
    if label == 'arm_swing':
        distance = np.linalg.norm(np.diff(x[:, wrists], axis=0), axis=2).sum(0)
        wrists = [wrists[int(distance.argmax())]]
    if screen is None:
        return [(i+1, 'left' if j == 15 else 'right', *row[j])
                for i, row in enumerate(x) for j in wrists]
    # Smooth once across the source sequence, preserving the screen camera reference.
    path = screen.copy()
    for _ in range(3):
        pad = np.pad(path, ((1,1),(0,0),(0,0)), mode='edge')
        path = (pad[:-2]+2*pad[1:-1]+pad[2:])/4
    return [(i+1,'left' if j==15 else 'right',*row[j],x[i,j,2])
            for i,row in enumerate(path) for j in wrists]


def overlay(path, dest, title, count):
    cap = cv2.VideoCapture(str(path))
    size = tuple(int(cap.get(k)) for k in (3, 4))
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*'mp4v'), cap.get(5), size)
    try:
        if not writer.isOpened():
            raise ValueError(f"Cannot write {dest}")
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Video length mismatch: {path}")
            scale = size[0] / 700
            cv2.rectangle(frame, (0, 0), (size[0], int(scale*55)), (25, 25, 25), -1)
            cv2.putText(frame, title, (5, int(scale*38)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (255, 255, 255), max(1, round(scale*2)), cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
        cap.release()
