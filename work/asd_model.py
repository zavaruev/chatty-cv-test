"""Small causal ASD model used for training and exported to ONNX for the image."""
import torch
import torch.nn as nn


def conv_block(cin, cout, pool=True):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class MouthEnc(nn.Module):
    def __init__(self, out=64):
        super().__init__()
        self.net = nn.Sequential(conv_block(5, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, out),
                                nn.AdaptiveAvgPool2d(1))

    def forward(self, x):
        return self.net(x).flatten(1)


class FaceEnc(nn.Module):
    def __init__(self, out=32):
        super().__init__()
        self.net = nn.Sequential(conv_block(1, 16), conv_block(16, 32), conv_block(32, out),
                                nn.AdaptiveAvgPool2d(1))

    def forward(self, x):
        return self.net(x).flatten(1)


class AudioEnc(nn.Module):
    def __init__(self, out=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(40, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, out, 3, padding=1, bias=False), nn.BatchNorm1d(out), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1))

    def forward(self, x):
        return self.net(x).flatten(1)


class ASDNet(nn.Module):
    def __init__(self, use_audio=True, hidden=96):
        super().__init__()
        self.use_audio = use_audio
        self.mouth = MouthEnc(64)
        self.face = FaceEnc(32)
        self.audio = AudioEnc(64) if use_audio else None
        fin = 96 + (64 if use_audio else 0)
        self.head = nn.Sequential(nn.Linear(fin, hidden), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Linear(hidden, 1))

    def forward(self, mouth, face, mel=None):
        z = [self.mouth(mouth), self.face(face)]
        if self.use_audio:
            z.append(self.audio(mel))
        return self.head(torch.cat(z, 1)).flatten(1)


class SeqASDNet(nn.Module):
    """Causal track model: per-row encoders -> unidirectional GRU over the track -> per-row score."""

    def __init__(self, use_audio=True, hidden=96, rnn=96):
        super().__init__()
        self.use_audio = use_audio
        self.mouth = MouthEnc(64)
        self.face = FaceEnc(32)
        self.audio = AudioEnc(64) if use_audio else None
        fin = 96 + (64 if use_audio else 0)
        self.inp = nn.Sequential(nn.Linear(fin, hidden), nn.ReLU(inplace=True))
        self.rnn = nn.GRU(hidden, rnn, num_layers=1, batch_first=True)
        self.head = nn.Linear(rnn, 1)

    def forward(self, mouth, face, mel=None):
        # mouth: B,T,5,48,48  face: B,T,1,64,64  mel: B,T,40,60
        b, t = mouth.shape[:2]
        z = [self.mouth(mouth.reshape(b * t, *mouth.shape[2:])).reshape(b, t, -1),
             self.face(face.reshape(b * t, *face.shape[2:])).reshape(b, t, -1)]
        if self.use_audio:
            z.append(self.audio(mel.reshape(b * t, *mel.shape[2:])).reshape(b, t, -1))
        h, _ = self.rnn(self.inp(torch.cat(z, -1)))
        return self.head(h).squeeze(-1)
