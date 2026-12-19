"""학습에 쓰지 않은 영상에서 정확도와 혼동행렬을 저장한다."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parents[1]


def main():
    labels = json.loads((ROOT / 'data/dataset/labels.json').read_text())
    names = list(labels)
    model = ActionMLP(len(labels))
    model.load_state_dict(torch.load(ROOT / 'checkpoints/baseline_mlp.pth',
                                    map_location='cpu', weights_only=True))
    model.eval()
    data = np.load(ROOT / 'data/dataset/test.npz')
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(data['X'])), dim=1).numpy()
    window_predictions = probabilities.argmax(1)
    # 같은 영상에서 나온 겹치는 구간들을 독립 영상으로 세지 않는다.
    truths, predictions, videos = [], [], []
    for video_id in np.unique(data['video_ids']):
        mask = data['video_ids'] == video_id
        truth = np.unique(data['y'][mask])
        if len(truth) != 1:
            raise ValueError('Mixed labels within one video.')
        predicted = int(probabilities[mask].mean(0).argmax())
        truths.append(int(truth[0]))
        predictions.append(predicted)
        videos.append({'video_id': str(video_id), 'true_class': names[truth[0]],
                       'predicted_class': names[predicted],
                       'window_count': int(mask.sum())})
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(matrix, (truths, predictions), 1)
    metrics = {'test_video_count': len(videos),
               'test_video_accuracy': float(np.mean(np.array(truths) == predictions)),
               'test_window_count': len(window_predictions),
               'test_window_accuracy': float(np.mean(window_predictions == data['y'])),
               'confusion_matrix_unit': 'original video',
               'confusion_matrix': matrix.tolist(), 'classes': names,
               'videos': videos,
               'limitation': 'Small Assignment 5 pilot; not a final generalization result.'}
    (ROOT / 'results/metrics.json').write_text(json.dumps(metrics, indent=2))
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max(1, matrix.max()))
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           xticklabels=names, yticklabels=names,
           xlabel='Predicted class', ylabel='True class',
           title=f'Test videos: {len(videos)} | Accuracy: {metrics["test_video_accuracy"]:.1%}')
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', color='black')
    fig.savefig(ROOT / 'results/confusion_matrix.png', dpi=160)
    plt.close(fig)
    history = json.loads((ROOT / 'results/training_history.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    axes[0].plot([r['epoch'] for r in history], [r['train_loss'] for r in history])
    axes[0].set(xlabel='Epoch', ylabel='Training loss')
    axes[1].plot([r['epoch'] for r in history], [r['train_accuracy'] for r in history], label='Training windows')
    axes[1].axhline(metrics['test_video_accuracy'], color='orange', linestyle='--', label='Final test videos')
    axes[1].set(xlabel='Epoch', ylabel='Accuracy', ylim=(0, 1.05))
    axes[1].legend()
    fig.savefig(ROOT / 'results/accuracy.png', dpi=160)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
