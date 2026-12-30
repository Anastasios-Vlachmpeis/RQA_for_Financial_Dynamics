"""The two CNNs and one shared training routine. Needs torch.

Both networks have 1,313 weights. Both add to the same fixed HAR logit through a last layer that starts at zero,
so before training each one gives exactly the HAR forecast."""
import torch
import torch.nn.functional as F
from torch import nn

from geobench.readers import PlotCNN, har_logit


class SeriesCNN(nn.Module):
    """1D twin of geobench.readers.PlotCNN. A 9-day filter has as many weights as a 3 x 3 plot filter, and pooling
    to 4 time blocks gives the same 64 features as pooling a plot to 2 x 2."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(1, 8, 9), nn.ReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(8, 16, 9), nn.ReLU(), nn.AdaptiveAvgPool1d(4), nn.Flatten())
        self.head = nn.Linear(64, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, offset):
        return self.head(self.body(x)).flatten() + offset


PATTERNS = torch.tensor([[(c >> k) & 1 for k in range(9)] for c in range(512)], dtype=torch.float32)


def pattern_codes(plots, chunk=512):
    """Number (0-511) of the 3 x 3 pattern of black and white cells at each position, in groups of 2 x 2 positions."""
    kernel = (2 ** torch.arange(9)).view(1, 1, 3, 3).float()
    out = []
    for c in plots.split(chunk):
        codes = F.conv2d(c[:, None].float(), kernel).int()[:, 0]
        k = codes.shape[-1] // 2
        out.append(codes.view(len(c), k, 2, k, 2).permute(0, 1, 3, 2, 4).reshape(len(c), k, k, 4))
    return torch.cat(out)


def plot_forward(net, codes, offset):
    """Same output and gradients as net(plot, offset), about twice as fast. A 3 x 3 patch of a 0/1 plot has only
    512 possible patterns, so the first layer is computed once per pattern and looked up."""
    conv = net.body[0]
    table = F.relu(PATTERNS @ conv.weight.view(8, 9).T + conv.bias)
    b, k = codes.shape[:2]
    h = F.embedding_bag(codes.reshape(-1, 4), table, mode='max').view(b, k, k, 8).permute(0, 3, 1, 2)
    return net.head(net.body[3:](h)).flatten() + offset


def fit_predict(inputs, side, y, train, score, seed, lr, epochs, batch=64):
    """Train on `train` and return {epoch: probabilities on `score`} for each epoch count in `epochs`.
    inputs: plots (N, n, n) or series (N, 63); the shape picks the network. Everything else is identical, and at
    lr 0.001 and 10 epochs the plot CNN repeats geobench.readers.cnn_reader (checked in rawseries.check)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    offset = torch.tensor(har_logit(side, y, train), dtype=torch.float32)
    data = torch.from_numpy(inputs)
    yt = torch.tensor(y, dtype=torch.float32)
    net = PlotCNN() if inputs.ndim == 3 else SeriesCNN()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    train_t, score_t = torch.as_tensor(train), torch.as_tensor(score)
    is_plot = inputs.ndim == 3
    place = torch.full((len(data),), -1)
    place[train_t] = torch.arange(len(train))            # position of each day among the training days
    ready = pattern_codes(data[train_t]) if is_plot else data[train_t][:, None].float()
    forward = (lambda b: plot_forward(net, ready[place[b]], offset[b])) if is_plot else \
              (lambda b: net(ready[place[b]], offset[b]))
    out = {}
    for epoch in range(1, max(epochs) + 1):
        for b in train_t[torch.randperm(len(train), generator=g)].split(batch):
            opt.zero_grad()
            loss_fn(forward(b), yt[b]).backward()
            opt.step()
        if epoch in epochs:
            with torch.inference_mode():
                p = torch.cat([net(data[c][:, None].float(), offset[c]) for c in score_t.split(1024)])
            out[epoch] = torch.sigmoid(p).numpy().astype(float)
    return out
