"""수업 MLP로 같은 시점의 1초·2초 안무 비교. 예비 실험과 독립 평가를 분리한다."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from p3_train_mlp import ActionMLP, EPOCHS, BATCH_SIZE, LEARNING_RATE

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['miniskirt', 'pretty25', 'tell_me']
SEEDS = (42, 43, 44)

def load_rows(pilot):
    if pilot:
        return [dict(video_id=c+'_01', class_name=c, split='train') for c in NAMES]
    rows = json.loads((ROOT/'data/splits.json').read_text())
    if len({r['video_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate video ID')
    for key in ['source_group', 'performer', 'session', 'url']:
        groups = {}
        for r in rows:
            value = r[key].strip()
            if not value or value.lower() in ('unknown','pending','?'):
                raise ValueError('Missing '+key)
            if groups.setdefault(value,r['split']) != r['split']:
                raise ValueError('Shared '+key+' across splits')
    for r in rows:
        if r['class_name'] not in NAMES or r['split'] not in ('train','val','test'):
            raise ValueError('Invalid class or split')
        if r['video_id'] in [c+'_01' for c in NAMES] and r['split']!='train':
            raise ValueError('Pilot training video must stay in training')
    for c in NAMES:
        group=[r for r in rows if r['class_name']==c]
        if len({r['source_group'] for r in group})<5 or {r['split'] for r in group}!={'train','val','test'}:
            raise ValueError('Check distinct originals and splits for '+c)
    return rows

def windows(rows, split, seconds):
    clips, labels, origins = [], [], []
    for r in rows:
        if r['split'] != split:
            continue
        vid, name = r['video_id'], r['class_name']
        seq = np.load(ROOT/'data/processed'/name/(vid+'.npy'))
        a,b = r.get('start_frame',0),r.get('end_frame',len(seq))
        if not (0<=a<b<=len(seq) and b-a>=60 and np.isfinite(seq[a:b]).all()):
            raise ValueError('Check interval '+vid)
        # 두 조건 모두 같은 중심과 15프레임 간격을 사용한다.
        for start in range(a,b-59,15):
            block = seq[start:start+60]
            clip = block[15:45] if seconds==1 else block.reshape(30,2,33,3).mean(axis=1)
            clips.append(clip.reshape(30,99))
            labels.append(NAMES.index(name))
            origins.append((vid,start+30))
    return torch.tensor(np.stack(clips),dtype=torch.float32),torch.tensor(labels),origins

def train(data, seed):
    x,y,_=data
    torch.manual_seed(seed)
    model=ActionMLP()
    opt=torch.optim.Adam(model.parameters(),lr=LEARNING_RATE)
    criterion=torch.nn.CrossEntropyLoss()
    loader=DataLoader(TensorDataset(x,y),batch_size=BATCH_SIZE,shuffle=True)
    for _ in range(EPOCHS):
        for a,b in loader:
            opt.zero_grad()
            loss=criterion(model(a),b)
            loss.backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def score(model,data):
    x,y,origins=data
    prob=model(x).softmax(1).numpy()
    actual=y.numpy()
    predicted=prob.argmax(1)
    matrix=np.zeros((3,3),int)
    np.add.at(matrix,(actual,predicted),1)
    errors=[dict(video=origins[i][0],center_s=round(origins[i][1]/30,2),predicted=NAMES[predicted[i]])
            for i in np.flatnonzero(predicted!=actual)]
    vids=np.array([v for v,_ in origins])
    per_video=[]
    for v in np.unique(vids):
        mask=vids==v
        avg=prob[mask].mean(axis=0)
        per_video.append(dict(id=str(v),actual=NAMES[actual[mask][0]],prediction=NAMES[avg.argmax()],confidence=float(avg.max())))
    return dict(windows=len(y),correct=int(matrix.trace()),accuracy=float(matrix.trace()/len(y)),
                confusion=matrix.tolist(),errors=errors,videos=per_video,
                video_accuracy=float(np.mean([v['actual']==v['prediction'] for v in per_video])))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['pilot','trimmed','validation','test'],default='pilot')
    args=parser.parse_args()
    torch.set_num_threads(4)
    pilot=args.mode in ('pilot','trimmed')
    rows=load_rows(pilot)
    if args.mode=='trimmed':
        for r in rows:
            if r['class_name']=='tell_me':
                r['start_frame']=105  # 3.5초부터 동작을 확인한 뒤 시작
    folder=ROOT/'results'/args.mode
    folder.mkdir(parents=True,exist_ok=True)
    if args.mode=='test':
        # 미리 고정한 기본 모델과 검증에서 선택한 모델만 평가한다.
        val=ROOT/'results/validation'
        chosen=json.loads((val/'summary.json').read_text())['selected_seconds']
        report={}
        for sec in sorted({1,chosen}):
            model=ActionMLP()
            model.load_state_dict(torch.load(val/f'mlp_{sec}s.pth',weights_only=True))
            report[str(sec)]=score(model.eval(),windows(rows,'test',sec))
        (folder/'metrics.json').write_text(json.dumps(dict(classes=NAMES,selected=chosen,results=report),indent=2))
        return
    report=dict(classes=NAMES,measure='train_window_accuracy' if pilot else 'validation_video_accuracy',runs=[])
    means={}
    for sec in (1,2):
        train_data=windows(rows,'train',sec)
        evaluation=train_data if pilot else windows(rows,'val',sec)
        values=[]
        for seed in SEEDS:
            model=train(train_data,seed)
            if seed==42:
                torch.save(model.state_dict(),folder/f'mlp_{sec}s.pth')
            result=score(model,evaluation)
            report['runs'].append(dict(seconds=sec,seed=seed,**result))
            values.append(result['accuracy' if pilot else 'video_accuracy'])
            print(sec,seed,result['correct'],result['windows'],result['confusion'])
        means[sec]=dict(mean=float(np.mean(values)),std=float(np.std(values)))
    report['summary']=means
    if not pilot:
        report['selected_seconds']=max(means,key=lambda s:means[s]['mean'])
    print(means)
    (folder/'summary.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
