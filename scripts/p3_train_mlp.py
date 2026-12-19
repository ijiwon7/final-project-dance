"""수업의 MLP 구조를 유지하고 출력 수를 세 클래스에 맞춘다."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
EPOCHS, BATCH_SIZE, LEARNING_RATE = 30, 16, 0.001


class ActionMLP(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(30 * 99, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.network(x)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    data = np.load(ROOT / 'data/dataset/train.npz')
    labels = json.loads((ROOT / 'data/dataset/labels.json').read_text())
    model = ActionMLP(len(labels))
    loader = DataLoader(TensorDataset(torch.from_numpy(data['X']),
                                    torch.from_numpy(data['y'])),
                        batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    history = []
    # 테스트 결과로 epoch를 고르지 않는다. 고정한 30 epoch를 학습한다.
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, count = 0.0, 0, 0
        for x, y in loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            count += len(y)
        row = {'epoch': epoch + 1, 'train_loss': total_loss / count,
               'train_accuracy': correct / count}
        history.append(row)
        print(row, flush=True)
    (ROOT / 'checkpoints').mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / 'checkpoints/baseline_mlp.pth')
    (ROOT / 'results/training_history.json').write_text(json.dumps(history, indent=2))


if __name__ == '__main__':
    main()
