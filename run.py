from pathlib import Path
import argparse
import csv
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LABELS = ['arm_swing', 'arms_spread', 'foot_stomp']


def write_csv(path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def inventory():
    manifest = DATA/'segments.csv'
    if manifest.exists():
        entries = []
        sources = {}
        with manifest.open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                key, part, label = row['id'], row['split'], row['label']
                if sources.setdefault(row['source'],part) != part:
                    raise ValueError('Source appears in two splits')
                path = DATA/part/label/(key+'.mp4')
                if not path.exists():
                    raise FileNotFoundError(f'{path} missing. Use --replay with saved keypoints.')
                entries.append((key,part,label,path))
        print('Source split:',sources)
        return entries
    entries = []
    ready = True
    rng = np.random.default_rng(42)
    for split, need in [('train', 5), ('test', 2)]:
        for label in LABELS:
            folder = DATA / split / label
            folder.mkdir(parents=True, exist_ok=True)
            files = sorted(p for p in folder.iterdir()
                           if p.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv'} and p.is_file())
            print(f"{split}/{label}: {len(files)}/{need}")
            ready &= len(files) >= need
            rng.shuffle(files)
            for i, path in enumerate(files):
                part = 'val' if split == 'train' and i < max(1, round(.2*len(files))) else split
                entries.append((part, label, path))
    if not ready:
        return []
    seen = {}
    for part, label, path in entries:
        with path.open('rb') as f:
            key = hashlib.file_digest(f, 'sha256').hexdigest()
        if key in seen:
            raise ValueError(f"Duplicate video: {path} and {seen[key][2]}")
        seen[key] = (part, label, path)
    return [(key, *row) for key, row in seen.items()]


def prepare(entries):
    from scripts.pose import extract
    cache = DATA / 'keypoints'
    cache.mkdir(parents=True,exist_ok=True)
    rows = []
    for key, part, label, path in entries:
        target = cache / (key + '.npz')
        if target.exists():
            with np.load(target) as saved:
                if 'screen' in saved:
                    rows.append([key, part, label])
                    continue
        if path.exists():
            print('Extracting', path.name, flush=True)
            result = extract(path)
            temp = target.with_suffix('.tmp.npz')
            np.savez_compressed(temp, **result)
            temp.replace(target)
        rows.append([key, part, label])
    write_csv(DATA / 'labels.csv', ['id','split','label'], rows)
    return {key:path for key, _, _, path in entries}


def load():
    clips = []
    with (DATA / 'labels.csv').open(encoding='utf-8') as f:
        for key, split, label in list(csv.reader(f))[1:]:
            with np.load(DATA / 'keypoints' / (key+'.npz')) as d:
                clips.append(dict(id=key, split=split, y=LABELS.index(label), **dict(d)))
    return clips


def windows(clip, mode):
    from scripts.pose import ground
    if mode in ('motion','motion_screen'):
        # Translation-independent joint excursions over a single labelled action.
        features = []
        sources = [clip['xyz']]
        if mode == 'motion_screen':
            sources.append(clip['screen'])
        for coords in sources:
            smooth = (coords[:-2]+2*coords[1:-1]+coords[2:])/4
            for joint, anchor in [(15,11),(13,11),(25,23),(27,23),(31,23)]:
                rel = smooth[:,joint:joint+2]-smooth[:,anchor:anchor+2]
                span = np.linalg.norm(np.ptp(rel,axis=0),axis=1)
                features.extend(sorted(span))
        return np.array(features,np.float32).reshape(1,1,-1)
    x = ground(clip['xyz'])
    if mode != 'baseline':
        x = x[:, [11,12,13,14,15,16,23,24,25,26,27,28,31,32]]
    if mode == 'velocity':
        x = np.concatenate([x, np.diff(x, axis=0, prepend=x[:1])*float(clip['fps'])], axis=2)
    return np.stack([x[i:i+30].reshape(30,-1) for i in range(0,len(x)-29,15)])


def evaluate(model, samples):
    import torch
    model.eval()
    with torch.no_grad():
        scores = torch.stack([model(x).softmax(1).mean(0) for x, _ in samples])
        truth = torch.tensor([y for _, y in samples])
        loss = torch.nn.functional.nll_loss(scores.clamp_min(1e-9).log(), truth)
        return float(loss), float((scores.argmax(1)==truth).float().mean()), scores.numpy()


def fit(train, val, mode, folder, model_factory=None):
    import torch
    from scripts.model import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE
    torch.manual_seed(42)
    def samples(clips):
        return [(torch.from_numpy(windows(c, mode)), c['y']) for c in clips]
    training, validation = samples(train), samples(val)
    x = torch.cat([a for a,_ in training])
    y = torch.cat([torch.full((len(a),), b) for a,b in training])
    if model_factory is None:
        model = ActionMLP(x.shape[1]*x.shape[-1], len(LABELS))
    else:
        model = model_factory(x.shape[-1], len(LABELS))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    best = (-1, -float('inf'))
    for epoch in range(1,EPOCHS+1):
        model.train()
        for idx in torch.randperm(len(x)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        tl, ta, _ = evaluate(model, training)
        vl, va, _ = evaluate(model, validation)
        history.append((epoch,tl,ta,vl,va))
        if (va,-vl) > best:
            best = va,-vl
            state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            best_epoch = epoch
    model.load_state_dict(state)
    write_csv(folder/'history.csv', ['epoch','train_loss','train_accuracy','val_loss','val_accuracy'],history)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(9,4))
    values = np.asarray(history)
    for j, title in enumerate(['Loss','Accuracy']):
        axes[j].plot(values[:,0],values[:,1+j],label='Train')
        axes[j].plot(values[:,0],values[:,3+j],label='Validation')
        axes[j].set(title=title,xlabel='Epoch')
        axes[j].legend()
    fig.tight_layout()
    fig.savefig(folder/'learning.png')
    plt.close(fig)
    _, _, scores = evaluate(model,validation)
    report(folder,val,scores)
    return best, best_epoch, model


def report(folder, clips, scores):
    import matplotlib.pyplot as plt
    cm = np.zeros((3,3),int)
    rows = []
    for c, prob in zip(clips,scores):
        pred = int(prob.argmax())
        cm[c['y'],pred] += 1
        rows.append([c['id'],LABELS[c['y']],LABELS[pred],float(prob.max()),float(c['valid'].mean())])
    headers = ['id','actual','prediction','confidence','pose_coverage']
    write_csv(folder/'predictions.csv',headers,rows)
    write_csv(folder/'errors.csv',headers,[r for r in rows if r[1]!=r[2]])
    fig, ax = plt.subplots(figsize=(6,5))
    ax.imshow(cm,cmap='Blues',vmin=0)
    ax.set_xticks(range(3),LABELS,rotation=15)
    ax.set_yticks(range(3),LABELS)
    ax.set(xlabel='Predicted',ylabel='True',title=f'Video accuracy {cm.trace()/cm.sum():.1%}')
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black')
    fig.tight_layout()
    fig.savefig(folder/'confusion.png')
    plt.close(fig)


def run(clips, paths):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    from scripts.pose import guides, overlay
    torch.set_num_threads(1)
    train,val,test = [[c for c in clips if c['split']==part] for part in ('train','val','test')]
    results = ROOT/'results'
    models = ROOT/'checkpoints'
    models.mkdir(exist_ok=True)
    ranking = []
    candidates = {}
    for mode in ['baseline','joints','velocity','motion','motion_screen']:
        metric, epoch, model = fit(train,val,mode,results/mode)
        candidates[mode] = model
        ranking.append((mode,epoch,metric[0],-metric[1]))
        torch.save(model.state_dict(),models/(mode+'.pth'))
    write_csv(results/'validation.csv',['model','epoch','accuracy','loss'],ranking)
    mode = max(ranking,key=lambda r:(r[2],-r[3]))[0]
    model = candidates[mode]
    torch.save(dict(mode=mode, labels=LABELS, state=model.state_dict()),models/'best_mlp.pth')
    _,acc,scores = evaluate(model,[(torch.from_numpy(windows(c,mode)),c['y']) for c in test])
    report(results/'test',test,scores)
    _,_,reference = evaluate(candidates['baseline'],[(torch.from_numpy(windows(c,'baseline')),c['y']) for c in test])
    report(results/'baseline_test',test,reference)
    print(f'Selected {mode}, test accuracy {acc:.1%}')
    for c, prob in zip(test,scores):
        key = c['id']
        label = LABELS[prob.argmax()]
        extra = DATA/'keypoints'/(key+'_fx.npz')
        if extra.exists() and label == 'foot_stomp':
            with np.load(extra) as extended:
                points = guides(extended['xyz'],label,extended['screen'])
        else:
            points = guides(c['xyz'],label,c.get('screen'))
        if not points:
            print('Check foot contact:',key)
        write_csv(results/'guides'/(key+'.csv'),['frame','track','x','y','z','fps'],
                  [(*p,float(c['fps'])) for p in points])
        if paths:
            dest = ROOT/'output'
            dest.mkdir(exist_ok=True)
            overlay(paths[key],dest/(key+'.mp4'),f"Pred: {label} {prob.max():.0%} | True: {LABELS[c['y']]}",len(c['xyz']))
    if paths:
        write_csv(ROOT/'output'/'sources.csv',['id','file'],[(k,p.relative_to(ROOT)) for k,p in paths.items()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true',help='Train and evaluate from saved keypoints')
    parser.add_argument('--check',action='store_true',help='Check video counts and duplicates')
    args = parser.parse_args()
    if args.replay:
        run(load(),{})
    else:
        entries = inventory()
        if entries and not args.check:
            paths = prepare(entries)
            run(load(),paths)
        elif not entries:
            print('Waiting for videos. See README.md.')
