import torch
import torch.nn as nn

# Characters the model can read. Index 0 is reserved for the CTC "blank".
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0
NUM_CLASSES = len(CHARS) + 1

char2idx = {c: i + 1 for i, c in enumerate(CHARS)}
idx2char = {i + 1: c for i, c in enumerate(CHARS)}


def encode(text):
    """'2AB1234' -> list of ints (spaces are ignored)."""
    return [char2idx[c] for c in text.replace(" ", "").upper() if c in char2idx]


def decode_greedy(log_probs):
    """log_probs: (T, B, C) -> list of B strings (collapse repeats, drop blanks)."""
    best = log_probs.argmax(dim=2).transpose(0, 1)  # (B, T)
    results = []
    for seq in best.tolist():
        out, prev = [], BLANK
        for idx in seq:
            if idx != prev and idx != BLANK:
                out.append(idx2char[idx])
            prev = idx
        results.append("".join(out))
    return results


class CRNN(nn.Module):
    """Input: (B, 1, 32, 128) grayscale. Output: (T=32, B, NUM_CLASSES) log-probs."""

    def __init__(self, num_classes=NUM_CLASSES, hidden=128):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True)]

        self.cnn = nn.Sequential(
            *block(1, 64), nn.MaxPool2d(2, 2),            # 16 x 64
            *block(64, 128), nn.MaxPool2d(2, 2),          # 8 x 32
            *block(128, 256), *block(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),                 # 4 x 32
            *block(256, 512), nn.MaxPool2d((2, 1), (2, 1)),  # 2 x 32
            nn.Conv2d(512, 512, (2, 1)), nn.ReLU(True),   # 1 x 32
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2,
                           bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        f = self.cnn(x)                    # (B, 512, 1, 32)
        f = f.squeeze(2).permute(0, 2, 1)  # (B, 32, 512)
        out, _ = self.rnn(f)               # (B, 32, 256)
        out = self.fc(out)                 # (B, 32, C)
        return out.permute(1, 0, 2).log_softmax(2)  # (T, B, C) for CTCLoss


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CRNN().to(device)
    x = torch.randn(2, 1, 32, 128, device=device)
    y = model(x)
    print("device:", device)
    print("output shape:", tuple(y.shape), "(expected (32, 2, 37))")
    print("parameters:", sum(p.numel() for p in model.parameters()))
    print("encode('2AB 1234'):", encode("2AB 1234"))
    print("untrained decode:", decode_greedy(y.detach()))