"""짧은 구간을 만들기 전에 원본 영상 단위의 분할을 확인한다."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ_LENGTH, STRIDE = 30, 15  # 수업 코드와 같은 30 x 99 입력


def create_sequences(motion):
    return np.asarray([motion[start:start + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
                       for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)],
                      dtype=np.float32)


def main():
    manifest = ROOT / 'data/a5_splits.json'
    if not manifest.exists():
        raise ValueError('학습/테스트용 독립 영상이 더 필요합니다. data/a5_splits.json을 먼저 작성하세요.')
    rows = json.loads(manifest.read_text())
    labels = {name: i for i, name in enumerate(sorted({r['class_name'] for r in rows}))}
    if len(labels) < 3:
        raise ValueError('At least three classes are required.')
    groups = {}
    for row in rows:
        split = row['split']
        if split not in ('train', 'test'):
            raise ValueError('Use train/test for the Assignment 5 baseline run.')
        group = row['source_group']
        if group in groups and groups[group] != split:
            raise ValueError('Same source video in both splits: ' + group)
        groups[group] = split
    out = ROOT / 'data/dataset'
    out.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'test'):
        xs, ys, ids = [], [], []
        for name in labels:
            chosen = [r for r in rows if r['class_name'] == name and r['split'] == split]
            if not chosen:
                raise ValueError(f'{name}: independent {split} video missing')
            for row in chosen:
                motion = np.load(ROOT / 'data/processed' / name / (row['video_id'] + '.npy'))
                start = row.get('start_frame',0)
                end = row.get('end_frame',len(motion))
                if not 0 <= start < end <= len(motion):
                    raise ValueError('Invalid clip range')
                clips = create_sequences(motion[start:end])
                if len(clips) == 0:
                    raise ValueError('Video is too short: ' + row['video_id'])
                xs.extend(clips)
                ys.extend([labels[name]] * len(clips))
                ids.extend([row['video_id']] * len(clips))
        np.savez_compressed(out / (split + '.npz'), X=np.asarray(xs),
                            y=np.asarray(ys, dtype=np.int64), video_ids=np.asarray(ids))
        print(split, len(set(ids)), 'videos /', len(xs), 'windows')
    (out / 'labels.json').write_text(json.dumps(labels, indent=2))


if __name__ == '__main__':
    main()
