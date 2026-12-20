"""Compare temporal convolution with the course MLP using identical windows."""
import torch
from torch import nn
from run import ROOT, load, fit, write_csv


class TemporalCNN(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, classes),
        )

    def forward(self, x):
        return self.layers(x.transpose(1, 2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    clips = load()
    train = [c for c in clips if c['split'] == 'train']
    val = [c for c in clips if c['split'] == 'val']
    folder = ROOT / 'results' / 'cnn_comparison'
    results = []
    for name, factory in [('mlp', None), ('cnn', TemporalCNN)]:
        (acc, neg_loss), epoch, model = fit(train, val, 'baseline', folder / name, factory)
        results.append([name, epoch, acc, -neg_loss])
        if factory is TemporalCNN:
            (ROOT / 'checkpoints').mkdir(exist_ok=True)
            torch.save(model.state_dict(), ROOT / 'checkpoints' / 'temporal_cnn.pth')
    write_csv(folder / 'validation.csv', ['model','epoch','accuracy','loss'], results)
    print(results)
