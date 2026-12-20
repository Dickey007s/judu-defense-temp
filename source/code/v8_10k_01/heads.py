"""V8 loss module for V6-B hidden states. No model or weights are downloaded."""
import torch
from torch import nn
from torch.nn import functional as F

TYPES = "，。、；：？！"
PAIRS = "“”《》（）"


def targets(tag):
    kinds = [i for i, t in enumerate(TYPES) if t in tag]
    if len(kinds) > 1 or set(tag) - set(TYPES+PAIRS):
        raise ValueError(f"Unsupported tag {tag!r}")
    return bool(kinds), kinds[0] if kinds else -100, [float(t in tag) for t in PAIRS]


class V8Heads(nn.Module):
    """Attach in place of the original projection after initializing the V6 tagger."""
    def __init__(self, main, labels, summary, auxiliary=True):
        super().__init__()
        if len(labels) != 89 or main.out_features != len(labels):
            raise ValueError("Expected the frozen 89-label vocabulary")
        self.main = main
        self.auxiliary = auxiliary
        if auxiliary:
            self.boundary = nn.Linear(main.in_features, 2)
            self.kind = nn.Linear(main.in_features, len(TYPES))
            self.pair = nn.Linear(main.in_features, len(PAIRS))
        boundary, kind, pair = zip(*(targets(tag) for tag in labels))
        self.register_buffer("boundary_gold", torch.tensor(boundary, dtype=torch.long))
        self.register_buffer("type_gold", torch.tensor(kind, dtype=torch.long))
        self.register_buffer("pair_gold", torch.tensor(pair, dtype=torch.float32))
        self.register_buffer("type_weights", torch.tensor(
            [summary["type_weights"][k] for k in TYPES], dtype=torch.float32))
        self.genre_weights = summary["genre_weights"]
        self.to(device=main.weight.device, dtype=torch.float32)

    def forward(self, h):
        z = self.main(h.float())
        if not self.training:
            return z
        if not self.auxiliary:
            return (z,)
        return z, self.boundary(h.float()), self.kind(h.float()), self.pair(h.float())

    def loss(self, outputs, rows, logical_batch, weighted=True):
        """Sum this microbatch's contribution. Call backward once per microbatch.
        The denominator includes all samples in the effective batch, including
        those in other microbatches. No division by accumulation steps is needed.
        """
        device = outputs[0].device
        def weight(row):
            return self.genre_weights[row["genre"]] if weighted else 1.
        den = sum(weight(r) for r in logical_batch)
        y = torch.tensor([t for r in rows for t in r["y"]], device=device, dtype=torch.long)
        if not den or y.numel() != outputs[0].shape[0] or not ((0 <= y) & (y < 89)).all():
            raise ValueError("Bad training batch or labels")
        chunks = [len(r["y"]) for r in rows]
        def weighted_mean(vec, mask=None):
            means = []
            masks = mask.split(chunks) if mask is not None else [None]*len(rows)
            for part, valid in zip(vec.split(chunks), masks, strict=True):
                means.append(part.mean() if valid is None else part.sum()/valid.sum().clamp_min(1))
            weights = vec.new_tensor([weight(r) for r in rows])
            return torch.dot(torch.stack(means), weights) / den
        def ce(z,t,weights=None):
            return F.cross_entropy(z.float(), t, weight=weights, reduction="none", ignore_index=-100)
        total = weighted_mean(ce(outputs[0], y))
        if self.auxiliary:
            boundary,kind,pair=outputs[1:]
            t = self.type_gold[y]
            total = total + .30 * weighted_mean(ce(boundary,self.boundary_gold[y]))
            total = total + .40 * weighted_mean(ce(kind,t,self.type_weights), t != -100)
            pair_loss = F.binary_cross_entropy_with_logits(
                pair.float(), self.pair_gold[y], reduction="none", pos_weight=pair.new_full((6,),5.).float())
            total = total + .15 * weighted_mean(pair_loss.mean(-1))
        return total
