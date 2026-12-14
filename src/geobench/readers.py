"""The two readers. Both see the same HAR terms; only the recurrence input differs between arms."""
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression


def har_terms(x, ends):
    """Mean log of x over the last 1, 5 and 22 observations up to and including t."""
    lx = np.log(np.asarray(x, float))
    ends = np.asarray(ends)
    return np.column_stack([np.mean([lx[ends - j] for j in range(k)], axis=0) for k in (1, 5, 22)])


def _standardize(Z, fit):
    mu, sd = Z[fit].mean(0), Z[fit].std(0)
    return (Z - mu) / np.where(sd > 0, sd, 1)


class PlotCNN(nn.Module):
    """Small CNN whose output is added to a fixed HAR-logistic logit. The last layer starts at zero,
    so before training the model equals HAR-logistic exactly and can only learn an increment."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(8, 16, 3), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.head = nn.Linear(64, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, img, offset):
        return self.head(self.body(img)).flatten() + offset


def har_logit(side, y, fit):
    """Logit of an L2 logistic regression on the standardized HAR terms, fitted on `fit`."""
    Z = _standardize(np.asarray(side, float), fit)
    model = LogisticRegression(max_iter=2000).fit(Z[fit], y[fit])
    return model.decision_function(Z)


def cnn_reader(images, side, y, train, score, seed, epochs=10, lr=1e-3, batch=64):
    """HAR-logistic logit + CNN increment from the plot, both fitted on `train`; returns probabilities on
    `score`. A fixed budget of `epochs` for every arm, no early stopping (a pilot showed early stopping on
    a later sub-period reverted every arm to HAR, which hides real differences between arms).
    images: uint8 (N, n, n); side: (N, 3) HAR terms; y: 0/1."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    offset = torch.tensor(har_logit(side, y, train), dtype=torch.float32)
    imgs = torch.from_numpy(images)
    yt = torch.tensor(y, dtype=torch.float32)
    net = PlotCNN()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    train_t = torch.as_tensor(train)
    for _ in range(epochs):
        net.train()
        for b in train_t[torch.randperm(len(train), generator=g)].split(batch):
            opt.zero_grad()
            loss_fn(net(imgs[b][:, None].float(), offset[b]), yt[b]).backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        out = torch.cat([net(imgs[c][:, None].float(), offset[c]) for c in torch.as_tensor(score).split(1024)])
    return torch.sigmoid(out).numpy().astype(float)


def logistic_reader(features, y, fit, score):
    """L2 logistic regression on standardized features (HAR terms and/or RQA measures)."""
    Z = _standardize(np.asarray(features, float), fit)
    model = LogisticRegression(max_iter=2000).fit(Z[fit], y[fit])
    return model.predict_proba(Z[score])[:, 1]
