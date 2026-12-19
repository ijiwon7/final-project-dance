"""원본 단위로 먼저 분리한 뒤 두 입력 길이에 공통인 중심 시각을 사용한다."""
from p1_2 import ROOT
import json
import numpy as np

rows = json.loads((ROOT/'data/final.json').read_text())
labels = list(dict.fromkeys(r['label'] for r in rows))
out = ROOT/'data/dataset'

def main():
    assert len(rows)==len({r['url'] for r in rows})==len({r['id'] for r in rows})==18
    assert len(labels)==3
    out.mkdir(exist_ok=True)
    for split,n in [('train',4),('val',1),('test',1)]:
        items = [r for r in rows if r['split']==split]
        for label in labels:
            assert sum(r['label']==label for r in items)==n
        x,y,ids=[],[],[]
        for r in items:
            key=r['id']
            motion=np.load(ROOT/'data/processed'/key[:-3]/(key+'.npy'))
            clip=motion[r['start']:r['start']+300]
            assert clip.shape==(300,33,3) and np.isfinite(clip).all()
            for i in range(0,241,15):
                x.append(clip[i:i+60])
                ids.append(key)
                y.append(labels.index(r['label']))
        np.savez(out/(split+'.npz'),x=x,y=y,ids=ids)
        print(split,len(y))

if __name__=='__main__':
    main()
