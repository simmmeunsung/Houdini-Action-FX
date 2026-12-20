"""Generate coloured strips from wrist tracks and foot contacts in seconds."""
from math import cos, sin, pi, hypot, sqrt


def wrist_profile(samples, width, lifetime):
    # Interpolate a fixed path. Previously emitted positions never rotate with the arm.
    path = []
    for a,b in zip(samples,samples[1:]):
        for step in range(5):
            t = step/5
            path.append(tuple(u+(v-u)*t for u,v in zip(a,b)))
    path.append(samples[-1])
    distance = [0.]
    for a,b in zip(path,path[1:]):
        distance.append(distance[-1]+hypot(b[0]-a[0],b[1]-a[1]))
    normal = (0.,1.)
    for i,(x,y,z,age) in enumerate(path):
        a,b = path[max(0,i-3)], path[min(len(path)-1,i+3)]
        dx,dy = b[0]-a[0],b[1]-a[1]
        length = hypot(dx,dy)
        if length > 1e-7:
            normal = (-dy/length,dx/length)
        # Round the leading edge and taper the tail even on short tracks.
        radius = width*max(0.,1-age/lifetime)**1.3
        u = min(1.,(distance[-1]-distance[i])/max(width*1.6,1e-6))
        tail = min(1., distance[i]/max(width*3,1e-6))
        yield x,y,z,normal,radius*sqrt(u*(2-u))*tail


def strips(tracks, now, lifetime, width, speed):
    for track, rows in tracks.items():
        visible = []
        for row in rows:
            time = (int(row['frame']) - 1) / float(row['fps'])
            age = now - time
            if -1e-6 <= age <= lifetime:
                xyz = tuple(float(row[k]) for k in 'xyz')
                visible.append((*xyz, max(0., age)))

        if track == 'impact':
            for x, y, z, age in visible:
                fade = 1 - age / lifetime
                for delay, scale, color in [(0., 1., (1., .49, .08)),
                                             (.065, .42, (1., .85, .4)),
                                             (.14, .24, (1., .22, .035))]:
                    radius = speed * (age - delay)
                    if radius <= 0:
                        continue
                    half = min(radius*.45, width*scale*fade)
                    ring = []
                    for i in range(129):
                        angle = i*pi/64
                        ring.append([(x+r*cos(angle), y+.01, z+r*sin(angle))
                                     for r in (radius-half, radius+half)])
                    yield ring, color
            continue
        if len(visible) < 2:
            continue
        tint = (.04,.68,1.) if track == 'left' else (.72,.19,1.)
        profile = list(wrist_profile(visible,width,lifetime))
        for offset, thickness, color in [(0., 1., tint), (0., .25, (.85,1.,1.)),
                                         (1.65,.09,tint), (-1.65,.09,tint)]:
            ribbon = []
            for x,y,z,normal,w in profile:
                depth = z + (.002 if thickness == .25 else 0.)
                ribbon.append([(x+normal[0]*s*w,y+normal[1]*s*w,depth)
                               for s in (offset-thickness,offset+thickness)])
            yield ribbon, color
