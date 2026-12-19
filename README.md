# K-POP 커버 안무 세 가지 분류

음악과 자막을 제외하고 MediaPipe 관절 좌표만으로 예쁜 나이 25살, Tell Me, 짧은 치마를 분류했다. 새 영상 3편의 51구간에서 수업 MLP는 30개, 시간축 1D CNN은 40개를 맞혔다.

## 설치

macOS Apple Silicon, Python 3.10.22, CPU 기준이다. 저장소 최상위에서 실행한다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 재현 순서

```bash
python final/p1_2.py
python final/p2.py
python final/p3.py
python final/p4.py
python final/analyze.py
python final/demo.py --output demo.mp4
```

저장한 모델로 바로 예측하려면 p3만 생략한다. demo.mp4는 실행 위치에 저장된다. 영상 없이도 테스트 관절 재생과 구간별 예측을 볼 수 있다. 이클래스 제출본에는 같은 결과 옆에 원본 인물도 나온다. 원본 보유 시 마지막 명령에 `--videos videos.local.json`을 추가한다. 이 파일은 각 항목이 `{"video_id":"pretty25_06","source_path":"/path/to/file.mov"}` 형태인 JSON 배열로, 테스트 3편의 경로를 넣는다. 영상과 로컬 경로는 저장소에서 제외했다.

- [출처와 분할](data/final.json)에는 원본별 채널, URL, 라벨, 영역 [왼쪽, 위, 오른쪽, 아래], 30 Hz 기준 시작 프레임을 기록했다. 원본 18편을 먼저 학습 12편, 검증 3편, 테스트 3편으로 나눴다. 과제 5에서 결과를 본 02번은 학습에만 사용했다. 공개 커버의 실제 인물과 촬영일은 확정할 수 없어 채널과 촬영 배경, 화면 중복을 확인했다.
- data/raw_keypoints 아래 NPZ에 points (T,33,3), timestamps (초), frame_ids, detected를 담았다. 추출 코드는 scripts/p1_create_raw_keypoints.py다. 기존 NPZ로 시작하므로 영상 다운로드와 MediaPipe 재추출은 필요 없다.
- p1_2에서 누락을 보간하고 초당 30개로 맞춘 뒤 양쪽 앞발 중 낮은 쪽을 0으로 맞춘다. p2는 각 10초에서 0.5초 간격으로 17개 샘플을 만든다. 첫 시점은 NPZ의 첫 타임스탬프다.
- p3는 1초 MLP, 2초 MLP, 좌우 반전 추가, 시간축 CNN 순으로 비교한다. 시드 42·43·44, 30에포크, 배치 16, Adam 0.001, 교차 엔트로피를 사용했다. 검증 구간 평균으로 설정을 고르고 해당 설정의 중간 검증 성능을 낸 시드를 사용한다. 동률은 앞 순서를 우선한다. CPU 환경에 따라 미세한 차이가 날 수 있다.
- p4는 [검증 기록](results/final/validation.json)에서 선택한 모델과 기본 모델의 가중치를 불러온다. [테스트 결과](results/final/test.json)의 행은 정답, 열은 예측이며 순서는 예쁜 나이 25살, Tell Me, 짧은 치마다. [구간별 점수](results/final/predictions.csv)의 중심 시각은 10초 발췌본 기준이다.
- demo는 가장 가까운 구간 중심의 예측과 영상 전체의 평균 확률 판정을 표시한다. 각 영상은 정상 속도 10초와 가운데 6초의 0.5배속 재생으로 구성했다. 반복 재생은 추가 표본이 아니다.

## 평가 이후 변경 사항

12월 16일 평가 전에는 3편의 학습 구간에서 112/118(94.9%)이었다. [평가 전 기록](exam_1216/train_matrix.json)은 학습 결과이며 행·열 순서가 최종 실험과 다르다. 과제 5에서는 다른 3편 중 2편을 맞혔다. 이전 실험은 scripts, exam_1216 및 results 최상위에 보존했다. 기말 실험은 final 폴더를 사용한다.

| 테스트 대상 | MLP1 | CNN2 |
|---|---:|---:|
| 예쁜 나이 25살 | 5/17 | 14/17 |
| Tell Me | 11/17 | 17/17 |
| 짧은 치마 | 14/17 | 9/17 |
| 전체 구간 | 58.8% | 78.4% |
| 영상별 평균 확률 판정 | 2/3 | 3/3 |

짧은 치마 6~8초에서 Tell Me로 잘못 예측했다. 겹친 구간은 독립 표본이 아니며 테스트는 클래스마다 한 편이다. 영상 세 편의 성공률을 다른 사람 전체에 적용할 수 없다.
