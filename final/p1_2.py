"""수업의 높이 보정. 프레임을 삭제하지 않고 시간축을 유지한다."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def create_height_corrected_target(raw_seq):
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def prepare_motion(path):
    with np.load(path) as data:
        points = data['points'].copy()
        timestamps = data['timestamps']
    good = np.isfinite(points).all(axis=(1, 2))
    if good.mean() < 0.9 or good.sum() < 30:
        raise ValueError('Insufficient detections; check ROI/video: ' + str(path))
    # 누락 관절은 같은 영상의 앞뒤 유효 시각으로 선형 보간한다.
    for joint in range(33):
        for axis in range(3):
            points[:, joint, axis] = np.interp(
                timestamps, timestamps[good], points[good, joint, axis])
    # 각 영상만을 사용하여 고정 30 Hz 시간축으로 맞춘다.
    grid = np.arange(timestamps[0], timestamps[-1] + 1e-6, 1 / 30)
    motion = np.empty((len(grid), 33, 3), dtype=np.float32)
    for joint in range(33):
        for axis in range(3):
            motion[:, joint, axis] = np.interp(grid, timestamps, points[:, joint, axis])
    return create_height_corrected_target(motion)


def main():
    paths = sorted((ROOT / 'data/raw_keypoints').glob('*/*.npz'))
    if not paths:
        raise ValueError('Run p1 first.')
    for path in paths:
        motion = prepare_motion(path)
        out = ROOT / 'data/processed' / path.parent.name
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / (path.stem + '.npy'), motion)
        print(path.stem, motion.shape)


if __name__ == '__main__':
    main()
