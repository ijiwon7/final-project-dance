"""보고서의 검출 수, 검증 통계와 오답 집중 구간을 다시 계산한다."""
from p2 import ROOT, rows, labels, np, json
from p3 import folder

validation=json.loads((folder/'validation.json').read_text())
test=json.loads((folder/'test.json').read_text())
for name,run in validation['runs'].items():
    values=np.array(run['counts'])*100/51
    print(name,values.mean(),values.std())
total=miss=used_miss=0
for r in rows:
    k=r['id']
    d=np.load(ROOT/'data/raw_keypoints'/k[:-3]/(k+'.npz'))
    t=d['timestamps']-d['timestamps'][0]-r['start']/30
    total+=len(t)
    miss+=int(sum(~d['detected']))
    used_miss+=int(sum((t>=0)&(t<10)&~d['detected']))
print('sampled, missing, missing inside clips',total,miss,used_miss)
for model,result in test.items():
    print(model,result['matrix'])
    for k,v in result['videos'].items():
        print(k,v['hits'],labels[v['pred']],np.round(v['mean'],4))
        for i,p in enumerate(v['scores']):
            if np.argmax(p)!=v['truth']:
                print(i/2,i/2+2,labels[np.argmax(p)],round(max(p),4)) if model=='CNN2' else None
