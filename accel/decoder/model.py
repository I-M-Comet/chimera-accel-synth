"""The decoder: the decoder project's accelerometer model (IMU2Text's 2D conv + BiLSTM, its AccelCRNN with
axis="conv"), the same modules and names, so its checkpoints load. [batch, 300, 15] -> log-probabilities
[75 frames of 40 ms, batch, classes + blank (0)] for CTC."""
import torch.nn as nn
import torch.nn.functional as F


def block(conv, norm, drop):
    return nn.Sequential(conv, norm, nn.ReLU(), nn.Dropout(drop))


class AccelCRNN(nn.Module):
    def __init__(self, n_class, sensors=5, k=(32, 64, 128, 256, 256), kt=(21, 7, 5), hidden=128, drop=0.3):
        super().__init__()
        conv = lambda i, o, ks, **kw: nn.Conv2d(i, o, ks, bias=False, **kw)
        self.conv1 = block(conv(1, k[0], (1, kt[0]), padding=(0, kt[0] // 2)), nn.BatchNorm2d(k[0]), drop)
        self.conv2 = block(conv(k[0], k[1], (1, kt[1]), stride=(1, 2), padding=(0, kt[1] // 2)), nn.BatchNorm2d(k[1]), drop)
        self.axis_to_sensor = block(conv(k[1], k[2], (3, 1), stride=(3, 1)), nn.BatchNorm2d(k[2]), drop)
        self.sensor_to_all = block(conv(k[2], k[3], (sensors, 1)), nn.BatchNorm2d(k[3]), drop)
        self.time_down = block(nn.Conv1d(k[3], k[4], kt[2], stride=2, padding=kt[2] // 2, bias=False),
                               nn.BatchNorm1d(k[4]), drop)
        self.rnn = nn.LSTM(k[4], hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=drop)
        self.fc = nn.Linear(2 * hidden, n_class + 1)

    def forward(self, x):
        x = x.transpose(1, 2).unsqueeze(1)
        x = self.sensor_to_all(self.axis_to_sensor(self.conv2(self.conv1(x)))).squeeze(2)
        x = self.time_down(x).transpose(1, 2)
        return F.log_softmax(self.fc(self.rnn(x)[0]), -1).transpose(0, 1)
