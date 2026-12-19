# 3D 관절 좌표를 이용한 안무 분류

예쁜 나이 25살, Tell Me, 짧은 치마. 현재는 3편으로 실행한 학습 점검 단계다. 독립 영상에 대한 평가는 아직 진행하지 않았다.

## 실행 환경과 예비 실험

Python 3.10에서 프로젝트 폴더를 열고 실행한다. 원본 영상은 공개 저장소에 포함하지 않는다. 저장한 관절 데이터에서 시작한다.

```sh
python -m pip install -r requirements.txt
python scripts/p1_2_post_processing.py
python scripts/compare_windows.py --mode pilot
python scripts/compare_windows.py --mode trimmed
```

평가 전 118개에서 112개 정답(94.9%). 평가 이후 112개 공통 시점에서 1초 및 2초 평균 학습 정확도는 95.2%, 99.1%다. Tell Me의 앞 3.5초를 제외하면 105개 기준 96.2%, 100%였다. 각 모드의 결과는 results 아래 summary.json에 저장한다. 3회 평균이며 저장한 가중치는 시드 42다.

원본이 있는 로컬 환경에서 videos.local.json에 경로와 관심 영역을 기록한다. 필요하면 p1_create_raw_keypoints.py로 처음부터 추출한다. 기존 파일은 건너뛴다. 학습 비교 영상만 다시 만들려면 아래를 실행한다.

```sh
python scripts/review_windows.py
```

## 추가 영상 확보 후 독립 평가

data/splits.json에 각 영상의 video_id, class_name, source_group, performer, session, url, split(train/val/test)을 기록한다. 사용할 구간은 start_frame 이상 end_frame 미만으로 지정한다. 원본 단위 분할 후 compare_windows.py가 구간 생성, 학습, 평가를 처리한다. 기존 p2, p3, p4의 2분할 실습은 최종 평가와 분리한다.

```sh
python scripts/compare_windows.py --mode validation
python scripts/compare_windows.py --mode test
```

검증 영상 정확도의 세 시드 평균으로 입력 길이를 선택한다. 동률이면 1초를 유지한다. 사전에 고정한 시드 42의 가중치로 최종 기본 모델과 선정 모델을 테스트한다. 아직 독립 데이터가 없어 이 단계는 실행 전이다.

## 기본 MLP 예비 학습 기록

시험 전 예비 결과를 재현할 때는 관절 높이 보정 후 아래 두 명령을 실행한다. 두 그림은 학습 구간만 채점한 결과다. 독립 영상에 대한 테스트는 추가 데이터 확보 후 진행한다.

```sh
python exam_1216/check.py
python scripts/plot_pilot.py
```

![학습 정확도](results/training_accuracy.png)
![학습 구간 혼동 행렬](results/training_confusion_matrix.png)
