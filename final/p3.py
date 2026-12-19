"""학습과 검증만 수행한다. 검증 평균이 가장 높은 설정과 중간 성능 시드를 사용한다."""
from p2 import ROOT, out, json, np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

torch.set_num_threads(1)
seeds=[42,43,44]
configs=['MLP1','MLP2','Mirror2','CNN2']
folder=ROOT/'results/final'
weights=ROOT/'checkpoints'

def features(x, name):
    # 2초는 이웃한 두 시점의 평균을 써서 30개 시점으로 맞춘다.
    if name=='MLP1':
        return x[:,15:45].flatten(2)
    return ((x[:,::2]+x[:,1::2])/2).flatten(2)

def mirror(x):
    order=[0,4,5,6,1,2,3]+[j for i in range(7,33,2) for j in (i+1,i)]
    y=x[:,:,order].clone()
    y[:,:,:,0]*=-1
    return y

def model(name):
    if name=='CNN2':
        return nn.Sequential(nn.Conv1d(99,64,5,padding=2),nn.ReLU(),
            nn.Conv1d(64,64,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),nn.Linear(64,3))
    return nn.Sequential(nn.Flatten(),nn.Linear(2970,128),nn.ReLU(),
                         nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3))

def load(split,name,augment=False):
    d=np.load(out/(split+'.npz'))
    x,y=torch.from_numpy(d['x']),torch.from_numpy(d['y'])
    if augment:
        assert split=='train'
        x=torch.cat([x,mirror(x)])
        y=y.repeat(2)
    x=features(x,name)
    if name=='CNN2':
        x=x.transpose(1,2).contiguous()
    return x,y

def train(name,seed):
    torch.manual_seed(seed)
    x,y=load('train',name,name in ['Mirror2','CNN2'])
    vx,vy=load('val',name)
    net=model(name)
    loader=DataLoader(TensorDataset(x,y),batch_size=16,shuffle=True)
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    loss=nn.CrossEntropyLoss()
    history=[]
    for epoch in range(30):
        net.train()
        for a,b in loader:
            optimizer.zero_grad()
            loss(net(a),b).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            history.append([float(loss(net(x),y)),int((net(x).argmax(1)==y).sum()),
                            int((net(vx).argmax(1)==vy).sum())])
    return net,history

def main():
    folder.mkdir(exist_ok=True,parents=True)
    weights.mkdir(exist_ok=True)
    scores={}
    for name in configs:
        runs=[train(name,s) for s in seeds]
        counts=[h[-1][2] for _,h in runs]
        mid=counts.index(sorted(counts)[1])
        scores[name]=dict(counts=counts,seed=seeds[mid],history=[h for _,h in runs])
        torch.save(runs[mid][0].state_dict(),weights/(name+'.pt'))
        print(name,counts,seeds[mid],[h[-1][1] for _,h in runs],flush=True)
    winner=max(configs,key=lambda n:sum(scores[n]['counts']))
    print('selected',winner)
    (folder/'validation.json').write_text(json.dumps(dict(selected=winner,runs=scores)))

if __name__=='__main__':
    main()
