"""수업의 MediaPipe world 관절 추출을 로컬 영상과 1인 영역에 적용한다."""
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    videos = json.loads((ROOT / 'videos.local.json').read_text())
    reports = []
    for video in videos:
        out = ROOT / 'data/raw_keypoints' / video['class_name']
        out.mkdir(parents=True, exist_ok=True)
        dest = out / (video['video_id'] + '.npz')
        if dest.exists():
            print('Already extracted:', dest.name, flush=True)
            continue
        cap = cv2.VideoCapture(video['source_path'])
        if not cap.isOpened():
            raise ValueError('Cannot open: ' + video['source_path'])
        points, times, frame_ids = [], [], []
        frame_id, next_time = 0, 0.0
        last_time = -1.0
        fps = cap.get(cv2.CAP_PROP_FPS)
        with mp.solutions.pose.Pose(
            model_complexity=2, smooth_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if t <= last_time:
                    raise ValueError('Video timestamps are not increasing.')
                last_time = t
                current_frame = frame_id
                frame_id += 1
                # VFR 화면녹화의 실제 시간에 따라 초당 약 30장만 처리한다.
                if t + 1e-6 < next_time:
                    continue
                next_time = t + 1 / 30
                x1, y1, x2, y2 = video['roi']
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    raise ValueError('Empty ROI: ' + video['video_id'])
                result = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                pts = np.full((33, 3), np.nan, dtype=np.float32)
                if result.pose_world_landmarks:
                    pts = np.array([[lm.x, -lm.y, lm.z]
                                    for lm in result.pose_world_landmarks.landmark],
                                   dtype=np.float32)
                points.append(pts)
                times.append(t)
                frame_ids.append(current_frame)
        cap.release()
        if not points:
            raise ValueError('No sampled frames: ' + video['video_id'])
        points = np.asarray(points)
        detected = np.isfinite(points).all(axis=(1, 2))
        np.savez_compressed(dest, points=points, timestamps=times,
                            frame_ids=frame_ids, detected=detected)
        # 공유할 메타데이터에는 개인 로컬 경로를 포함하지 않는다.
        metadata = {k: v for k, v in video.items() if k != 'source_path'}
        dest.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        report = {'video_id': video['video_id'], 'decoded_frames': frame_id,
                  'sampled_frames': len(points), 'detected_frames': int(detected.sum()),
                  'detection_ratio': float(detected.mean()), 'container_fps': fps,
                  'sampled_end_seconds': float(times[-1])}
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    if reports:
        (ROOT / 'results/extraction.json').write_text(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
