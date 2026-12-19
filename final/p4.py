"""검증으로 고정한 모델과 기본 MLP만 별도 테스트 영상으로 평가한다."""
from p3 import *
from p2 import labels,rows
import csv

def predict(name):
    net=model(name)
    net.load_state_dict(torch.load(weights/(name+'.pt'),map_location='cpu',weights_only=True))
    net.eval()
    x,y=load('test',name)
    ids=np.load(out/'test.npz')['ids']
    with torch.no_grad():
        probs=net(x).softmax(1).numpy()
    cm=np.zeros((3,3),int)
    np.add.at(cm,(y.numpy(),probs.argmax(1)),1)
    videos={}
    for key in dict.fromkeys(ids.tolist()):
        p=probs[ids==key]
        truth=int(y[ids==key][0])
        videos[key]=dict(truth=truth,pred=int(p.mean(0).argmax()),mean=p.mean(0).tolist(),
                         hits=int((p.argmax(1)==truth).sum()),scores=p.tolist())
    print(name,cm.tolist(),int(cm.trace()))
    for k,v in videos.items():
        print(k,v['hits'],v['pred'],np.round(v['mean'],3),np.argmax(v['scores'],1))
    return dict(matrix=cm.tolist(),videos=videos)

def main():
    best=json.loads((folder/'validation.json').read_text())['selected']
    report={n:predict(n) for n in dict.fromkeys(['MLP1',best])}
    (folder/'test.json').write_text(json.dumps(report,indent=2))
    with (folder/'predictions.csv').open('w',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['video','center_sec','actual','prediction',*labels])
        for k,v in report[best]['videos'].items():
            for j,p in enumerate(v['scores']):
                writer.writerow([k,1+j/2,labels[v['truth']],labels[np.argmax(p)],*p])

if __name__=='__main__':
    main()
