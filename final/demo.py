"""기본 실행은 공개 좌표만 사용한다. --videos는 로컬 녹화본을 위한 옵션이다."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import json

root=Path(__file__).resolve().parents[1]
names=['Twenty-Five','Tell Me','Miniskirt']
edges=[(11,12),(11,23),(12,24),(23,24),(11,13),(13,15),(12,14),(14,16),
       (23,25),(25,27),(27,31),(24,26),(26,28),(28,32)]
ink=(72,48,23)
blue=(182,104,0)
green=(86,121,0)
red=(44,54,194)

def text(frame,s,x,y,scale=.8,color=ink,bold=2):
    cv2.putText(frame,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,bold,cv2.LINE_AA)

def pose(frame,p,cx,base,scale):
    def xy(a):
        return int(cx+a[0]*scale),int(base-a[1]*scale)
    for i,j in edges:
        cv2.line(frame,xy(p[i]),xy(p[j]),blue,5,cv2.LINE_AA)
    for i in set(sum(edges,())):
        cv2.circle(frame,xy(p[i]),5,ink,-1,cv2.LINE_AA)
    head=(p[7]+p[8])/2
    cv2.line(frame,xy(head),xy((p[11]+p[12])/2),blue,4,cv2.LINE_AA)
    cv2.circle(frame,xy(head),int(.09*scale),blue,-1,cv2.LINE_AA)

def frames(row,path):
    key=row['id']
    raw=np.load(root/'data/raw_keypoints'/key[:-3]/(key+'.npz'))
    start=float(raw['timestamps'][0])+row['start']/30
    cap=cv2.VideoCapture(path)
    x,y,u,v=row['roi']
    result=[]
    while len(result)<300:
        ok,b=cap.read()
        if not ok:
            raise ValueError(key)
        sec=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if sec<start+len(result)/30:
            continue
        b=b[y:v,x:u]
        factor=min(490/b.shape[1],620/b.shape[0])
        img=cv2.resize(b,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        while len(result)<300 and sec>=start+len(result)/30:
            result.append(img)
    cap.release()
    return result

def render(row,v,motion,images,index,replay):
    frame=np.full((720,1280,3),255,np.uint8)
    frame[:76]=ink
    key=row['id']
    label=v['truth']
    j=int(np.clip((index-30+7)//15,0,16))
    scores=v['scores'][j]
    pred=int(np.argmax(scores))
    color=green if pred==label else red
    text(frame,'K-POP   /   Dance recognition',32,49,1,(255,255,255))
    text(frame,'REPLAY   0.5x' if replay else 'TEST   1.0x',1000,49,.8,(255,255,255))
    if images:
        img=images[index]
        h,w=img.shape[:2]
        x,y=260-w//2,390-h//2
        frame[y:y+h,x:x+w]=img
        pose(frame,motion[index],670,605,254)
    else:
        pose(frame,motion[index],394,650,297)
    text(frame,'ACTUAL     '+names[label],843,151,.83)
    text(frame,'MATCH' if pred==label else 'MISMATCH',843,218,.85,color)
    text(frame,names[pred],843,276,1.45,color,3)
    for i,p in enumerate(scores):
        yy=340+64*i
        text(frame,names[i],844,yy,.71)
        text(frame,f'{100*p:.1f}%',1110,yy,.7)
        cv2.rectangle(frame,(844,yy+10),(1214,yy+19),(238,235,230),-1)
        cv2.rectangle(frame,(844,yy+10),(844+round(370*p),yy+19),color if i==pred else blue,-1)
    text(frame,f'Window   {j/2:.1f} - {j/2+2:.1f} s',844,547,.74)
    for k,s in enumerate(v['scores']):
        x=845+22*k
        cv2.rectangle(frame,(x,576),(x+18,593),green if np.argmax(s)==label else red,-1)
    cv2.circle(frame,(854+22*j,606),5,ink,-1)
    text(frame,'Clip prediction   '+names[v['pred']],844,656,.72)
    text(frame,key,539,688,.57)
    return frame

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--videos')
    ap.add_argument('--output',default='demo.mp4')
    args=ap.parse_args()
    files={}
    if args.videos:
        files={d['video_id']:d['source_path'] for d in json.loads(Path(args.videos).read_text())}
    folder=root/'results/final'
    name=json.loads((folder/'validation.json').read_text())['selected']
    videos=json.loads((folder/'test.json').read_text())[name]['videos']
    writer=cv2.VideoWriter(args.output,cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,720))
    assert writer.isOpened()
    for r in json.loads((root/'data/final.json').read_text()):
        if r['split']!='test':
            continue
        k=r['id']
        a=np.load(root/'data/processed'/k[:-3]/(k+'.npy'))[r['start']:r['start']+300]
        imgs=frames(r,files[k]) if files else None
        for replay,indices in [(False,range(300)),(True,range(75,255))]:
            for i in indices:
                frame=render(r,videos[k],a,imgs,i,replay)
                writer.write(frame)
                if replay:
                    writer.write(frame)
        print(k,flush=True)
    writer.release()

if __name__=='__main__':
    main()
