from pathlib import Path
import subprocess,sys
from run import DATA,ROOT,LABELS,write_csv
from scripts.pose import extract
import numpy as np

# Start times in seconds. Each 1.5 s interval covers one movement.
takes={
1: ([.45,3.8,10,12.8],[15.7,18.2],[23.45,25.85,28.4]),
2: ([1.15,4,7.25,10.15],[16.55,23.15],[29.75,31.45]),
3: ([.85,3.15,5.8,8],[14.25,16.6,21.25],[29.35,31.6,34.45]),
4: ([.55,3.05,5.15,7.25,36.35,42.05],[16.35,18.5,21,51.45,58.25],[26.5,28.45,60.3,62.15]),
5: ([1.15,3.75,6.4,10.05,31.65,36.4],[13.25,15.65,21.25,41,46.25],[23.45,25.05,50.8,52.35]),
7: ([.45,2.65,5.25,26.9,29],[10.5,13.15,33.55,36.65],[16.05,17.8,39.2,41.05]),
8: ([.35,2.95,5.35,7.65,21.6,24.15],[10.3,12.5,33,36.05],[14.7,16.3,39.5,41.85,43.85])
}
def process(n,folder):
    part='test' if n>=7 else 'val' if n==3 else 'train'
    for label,starts in zip(LABELS,takes[n]):
        for start in starts:
            key=f'data{n}_{round(start*100):04d}'
            path=DATA/part/label/(key+'.mp4')
            path.parent.mkdir(exist_ok=True,parents=True)
            target=DATA/'keypoints'/(key+'.npz')
            target.parent.mkdir(exist_ok=True)
            if target.exists() and path.exists(): continue
            subprocess.run(['ffmpeg','-loglevel','error','-threads','2','-y','-ss',str(start),'-i',str(folder/f'data{n}.mp4'),'-an','-vf','fps=30,scale=360:640,setsar=1','-frames:v','45','-preset','veryfast',str(path)],check=True)
            if target.exists(): continue
            try:
                d=extract(path)
            except ValueError as e:
                print(e,flush=True)
                continue
            np.savez_compressed(target,**d)
            print(key,label,round(d['valid'].mean(),2),flush=True)

if __name__=='__main__':
    import concurrent.futures
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        jobs=[pool.submit(process,n,Path(sys.argv[1])) for n in takes]
        for job in jobs: job.result()
    rows=[]
    for n,groups in takes.items():
        part='test' if n>=7 else 'val' if n==3 else 'train'
        spans=[]
        for label,starts in zip(LABELS,groups):
            for start in starts:
                key=f'data{n}_{round(start*100):04d}'
                if not (DATA/'keypoints'/(key+'.npz')).exists():
                    raise RuntimeError(f'Missing extraction: {key}')
                spans.append((start,start+1.5))
                rows.append([key,part,label,f'data{n}',start,start+1.5])
        spans.sort()
        assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
    write_csv(DATA/'segments.csv',['id','split','label','source','start','end'],rows)

