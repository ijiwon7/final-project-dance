"""같은 시점에서 두 MLP의 예측을 확인하는 예비 실험용 영상. 제출용 테스트와 별개."""
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from compare_windows import ROOT, NAMES, ActionMLP, load_rows, windows

def main():
    folder=ROOT/'results/pilot'
    labels=['Miniskirt','Pretty 25','Tell Me']
    files={r['video_id']:r for r in json.loads((ROOT/'videos.local.json').read_text())}
    runs=json.loads((folder/'summary.json').read_text())['runs']
    predictions=[]
    for sec in (1,2):
        x,y,index=windows(load_rows(True),'train',sec)
        model=ActionMLP()
        model.load_state_dict(torch.load(folder/f'mlp_{sec}s.pth',weights_only=True))
        with torch.no_grad():
            prob=model.eval()(x).softmax(1).numpy()
        ref=next(r for r in runs if r['seed']==42 and r['seconds']==sec)
        assert int((prob.argmax(1)==y.numpy()).sum())==ref['correct']
        predictions.append(prob)
    writer=cv2.VideoWriter(str(folder/'training_review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(1080,608))
    if not writer.isOpened():
        raise RuntimeError('Cannot open output')
    def put(s,x,y,scale=.75,color=(233,240,244)):
        cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)
    for video in dict.fromkeys(v for v,t in index):
        row=files[video]
        source=Path(row['source_path'])
        if not source.exists():
            import unicodedata
            source=Path(unicodedata.normalize('NFC',str(source)))
        cap=cv2.VideoCapture(str(source))
        ids=[i for i,(v,t) in enumerate(index) if v==video]
        left,top,right,bottom=row['roi']
        truth=NAMES.index(row['class_name'])
        t=-1
        for i in ids:
            for k in range(12):
                target=index[i][1]/30-.25+k/24
                while t<target:
                    ok,frame=cap.read()
                    if not ok: raise RuntimeError(video)
                    t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                canvas=np.full((608,1080,3),(36,28,19),np.uint8)
                roi=frame[top:bottom,left:right]
                h=round(roi.shape[0]*500/roi.shape[1])
                canvas[60:60+h,20:520]=cv2.resize(roi,(500,h))
                put('TRAINING REVIEW    /    SEED 42',20,39,.75,(210,203,120))
                put('Actual dance',560,107)
                put(labels[truth],560,159,1.25)
                for j,p in enumerate(predictions):
                    pred=p[i].argmax()
                    color=(157,223,102) if pred==truth else (99,145,255)
                    put(f'{j+1}s window',560,245+j*145)
                    put(labels[pred],560,291+j*145,1,color)
                    put(f'{100*p[i,pred]:.1f}%',905,291+j*145,.85,color)
                put(f'Window center   {index[i][1]/30:.1f} s',560,521,.7)
                put('Training clips only. Percentages show model confidence.',20,590,.65)
                writer.write(canvas)
        cap.release()
    writer.release()
    print('Checked',len(index),'windows per model')
if __name__=='__main__':
    main()
