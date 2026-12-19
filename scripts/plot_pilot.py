"""학습 구간만 채점한 예비 결과. 독립 테스트는 p4 결과와 구분한다."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]
folder=root/'exam_1216'
runs=json.loads((folder/'train_only.json').read_text())
history=runs['train_history']
matrix=json.loads((folder/'train_matrix.json').read_text())
m=np.array(matrix['rows_actual_cols_predicted'])
n=runs['train_windows']
assert m.sum()==n and m.trace()==history[-1]['train_correct']
dest=root/'results'
dest.mkdir(exist_ok=True)
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
a=[100*r['train_correct']/n for r in history]
ax.plot([r['epoch'] for r in history],a,color='#006c87',lw=2)
ax.set(xlabel='Epoch',ylabel='Training accuracy (%)',ylim=(0,101),
       title=f'MLP training accuracy   |   {m.trace()}/{n} windows ({a[-1]:.1f}%)')
ax.grid(axis='y',alpha=.2)
fig.savefig(dest/'training_accuracy.png',dpi=150)
plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4.5),layout='constrained')
names=[name.removesuffix('_01') for name in matrix['order']]
ax.imshow(m,cmap='Blues',vmin=0)
ax.set(xticks=range(3),yticks=range(3),xticklabels=names,yticklabels=names,
       xlabel='Predicted',ylabel='Actual',title='MLP confusion matrix   |   Training windows only')
for (i,j),count in np.ndenumerate(m):
    ax.text(j,i,str(count),ha='center',va='center',fontsize=15,color='white' if count>m.max()/2 else '#142333')
fig.savefig(dest/'training_confusion_matrix.png',dpi=150)
plt.close(fig)
