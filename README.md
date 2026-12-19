# K-POP 안무 3종 분류 · 과제 5

MediaPipe의 3차원 관절 좌표와 PyTorch MLP로 예쁜 나이 25살, Tell Me, 짧은 치마를 분류했다.

**테스트 영상 3편 중 2편 정답(66.7%)** · [정확도 그래프](results/accuracy.png) · [혼동 행렬](results/confusion_matrix.png) · [상세 결과](results/metrics.json)

| 실제 안무 | 모델 예측 |
|---|---|
| 예쁜 나이 25살 | 예쁜 나이 25살 |
| Tell Me | 예쁜 나이 25살 |
| 짧은 치마 | 짧은 치마 |

안무마다 서로 다른 두 녹화본 중 첫 번째는 학습에, 두 번째는 테스트에 사용했다. 원본별 분할은 [a5_splits.json](data/a5_splits.json)에 기록했다. 공개 커버 영상에서 추출한 좌표만 포함한다. 원본 링크와 촬영 정보는 추가 확인이 필요하다.

## 실험 방법
초당 30개 시점으로 보간한 뒤 발 높이를 맞췄다. 30프레임씩 15프레임 간격으로 잘라 학습 구간 118개를 얻었다. MLP 입력은 30 × 33 × 3이고 은닉층은 128, 64, 출력은 3이다. Adam, 학습률 0.001, 배치 16, 시드 42, 30에포크로 학습했다.

테스트는 각 녹화본에서 대응 동작이 있는 10초씩을 골라 한 편당 19개 구간을 만들었다. 57개 구간 중 22개를 맞혔다(38.6%). 한 편에서 얻은 구간별 예측 확률을 평균하고 가장 높은 안무를 고르면 3편 중 2편이 맞았다. 구간끼리 절반이 겹치며 안무별 테스트가 한 편뿐이므로 새 수행자에 대한 일반화 성능을 판단하기에는 자료가 적다.

## 재현 방법
Python 3.10에서 저장소 루트를 열고 순서대로 실행한다. 원본 영상 없이 저장된 관절 데이터로 시작할 수 있다.

```sh
python -m pip install -r requirements.txt
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p4_predict.py
```

학습된 가중치는 checkpoints/baseline_mlp.pth에 있다. 저장된 가중치를 사용할 때는 p3를 건너뛰면 된다. 아래 그림의 파란 선은 학습 과정의 구간 정답률이며 주황색 점선은 학습이 끝난 후 테스트 영상 3편을 채점한 값이다.

![Accuracy](results/accuracy.png)
![Confusion matrix](results/confusion_matrix.png)

## 이전 학습 실험
exam_1216은 평가 전 학습 기록이다. 학습에 쓴 구간에서 얻은 94.9%는 테스트 점수와 별개다. scripts/compare_windows.py의 pilot과 trimmed는 학습 구간 길이를 비교하는 예비 실험이다.
