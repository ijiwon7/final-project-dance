"""학습 동작 점검 전용. 검증 및 테스트 없이 모든 예시 영상을 사용한다."""
import sys, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root/'scripts'))
from p2_create_dataset import create_sequences
from p3_train_mlp import ActionMLP, EPOCHS, BATCH_SIZE, LEARNING_RATE
from p1_2_post_processing import create_height_corrected_target

torch.manual_seed(42)
torch.set_num_threads(4)
xs, ys, info = [], [], {}
for i,name in enumerate(['miniskirt','pretty25','tell_me']):
    path=root/'data/raw_keypoints'/name/(name+'_01.npz')
    data=np.load(path)
    p,t=data['points'],data['timestamps']
    assert np.isfinite(p).all() and np.all(np.diff(t)>0)
    grid=np.arange(t[0],t[-1]+1e-6,1/30)
    raw=np.stack([np.interp(grid,t,v) for v in p.reshape(len(t),99).T],axis=1).reshape(-1,33,3).astype('float32')
    fixed=np.load(root/'data/processed'/path.parent.name/(path.stem+'.npy'))
    np.testing.assert_allclose(fixed,create_height_corrected_target(raw),atol=1e-6)
    clips=create_sequences(fixed)
    xs.extend(clips)
    ys.extend([i]*len(clips))
    info[path.stem]=dict(samples=len(p),frames=len(fixed),windows=len(clips),nonoverlapping=len(fixed)//30,
        foot_y_before_m=float(raw[:,31:33,1].min(axis=1).mean()),foot_y_after_m=float(fixed[:,31:33,1].min(axis=1).mean()))
print(info)
assert len(info)==3
X=torch.from_numpy(np.array(xs))
Y=torch.tensor(ys)
model=ActionMLP()
loader=DataLoader(TensorDataset(X,Y),batch_size=BATCH_SIZE,shuffle=True)
opt=torch.optim.Adam(model.parameters(),lr=LEARNING_RATE)
criterion=torch.nn.CrossEntropyLoss()
history=[]
for epoch in range(1,EPOCHS+1):
    model.train()
    for x,y in loader:
        opt.zero_grad()
        loss=criterion(model(x),y)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        scores=model(X)
        row=dict(epoch=epoch,train_loss=criterion(scores,Y).item(),train_correct=int((scores.argmax(1)==Y).sum()))
        history.append(row)
        if epoch in (1,10,30): print(row)
(out/'train_only.json').write_text(json.dumps(dict(train_windows=len(Y),test_videos=0,inputs=info,train_history=history),indent=2))
matrix=np.zeros((3,3),dtype=int)
np.add.at(matrix,(Y.numpy(),scores.argmax(1).numpy()),1)
print(matrix)
(out/'train_matrix.json').write_text(json.dumps(dict(order=list(info),rows_actual_cols_predicted=matrix.tolist()),indent=2))
