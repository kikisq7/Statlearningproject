"""Pilot: do SGD, Adam, and Muon reach the same training loss with different
shifted-set functions on a separable, scale-mismatched dataset?

Robust signal is spread over `k` small coordinates; one large spurious
coordinate also separates the training data. On the shifted split the
spurious sign is flipped. Inputs are not standardized.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from optimizer_bias.optimizers import Muon  # noqa: E402


def make_split(n, k, a, b, noise, nuisance_dim, flip, generator):
    y = torch.randint(0, 2, (n,), generator=generator).float() * 2 - 1
    robust = a * y[:, None] + noise * torch.randn(n, k, generator=generator)
    sign = -y if flip else y
    spurious = b * sign + noise * torch.randn(n, generator=generator)
    nuisance = torch.randn(n, nuisance_dim, generator=generator)
    x = torch.cat((robust, spurious[:, None], nuisance), dim=1)
    return x, (y + 1) / 2


class Net(nn.Module):
    def __init__(self, d, hidden, activation):
        super().__init__()
        self.hidden = nn.Linear(d, hidden)
        self.output = nn.Linear(hidden, 1)
        self.activation = activation
        nn.init.kaiming_uniform_(self.hidden.weight, a=5**0.5)
        nn.init.zeros_(self.hidden.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        h = self.hidden(x)
        if self.activation == "relu":
            h = torch.relu(h)
        return self.output(h).squeeze(-1)


def make_opt(name, model, lr, head, aux_lr):
    primary = [model.hidden.weight]
    aux = [model.hidden.bias, model.output.weight, model.output.bias]
    if head == "all":
        matrices = [model.hidden.weight, model.output.weight]
        vectors = [model.hidden.bias, model.output.bias]
    else:
        matrices, vectors = primary, []
    opts = []
    if name == "sgd":
        params = matrices + vectors
        opts.append(torch.optim.SGD(params, lr=lr, momentum=0.9))
    elif name == "adam":
        params = matrices + vectors
        opts.append(torch.optim.Adam(params, lr=lr))
    elif name == "muon":
        opts.append(Muon(matrices, lr=lr, momentum=0.9))
        if vectors:
            opts.append(torch.optim.SGD(vectors, lr=aux_lr, momentum=0.9))
    if head == "shared":
        opts.append(torch.optim.SGD(aux, lr=aux_lr, momentum=0.9))
    return opts


def normalized(z):
    return z / z.square().mean().sqrt().clamp_min(1e-8)


def run(args):
    gen = torch.Generator().manual_seed(520)
    d = args.k + 1 + args.nuisance
    xtr, ytr = make_split(args.n, args.k, args.a, args.b, args.noise, args.nuisance, False, gen)
    xte, yte = make_split(2048, args.k, args.a, args.b, args.noise, args.nuisance, False, gen)
    xsh, ysh = make_split(2048, args.k, args.a, args.b, args.noise, args.nuisance, True, gen)

    targets = sorted(args.targets, reverse=True)
    lrs = {"sgd": args.lr_sgd, "adam": args.lr_adam, "muon": args.lr_muon}
    records = {}
    for opt_name, seed in itertools.product(["sgd", "adam", "muon"], range(args.seeds)):
        torch.manual_seed(seed)
        model = Net(d, args.hidden, args.activation)
        opts = make_opt(opt_name, model, lrs[opt_name], args.head, args.aux_lr)
        batch_gen = torch.Generator().manual_seed(1000 + seed)
        hit = {}
        for step in range(1, args.steps + 1):
            idx = torch.randint(0, args.n, (args.batch,), generator=batch_gen)
            loss = F.binary_cross_entropy_with_logits(model(xtr[idx]), ytr[idx])
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
            if step % args.eval_every == 0:
                with torch.no_grad():
                    full = float(F.binary_cross_entropy_with_logits(model(xtr), ytr))
                    if not np.isfinite(full):
                        break
                    for t in targets:
                        if t not in hit and full <= t:
                            ls = model(xsh)
                            lt = model(xte)
                            hit[t] = {
                                "step": step,
                                "loss": full,
                                "shift": ls.clone(),
                                "test": lt.clone(),
                                "shift_acc": float(((ls >= 0) == (ysh > 0.5)).float().mean()),
                                "test_acc": float(((lt >= 0) == (yte > 0.5)).float().mean()),
                                "w": (model.output.weight @ model.hidden.weight).squeeze(0).clone()
                                if args.activation == "linear"
                                else None,
                            }
                if len(hit) == len(targets):
                    break
        records[(opt_name, seed)] = hit
        reached = {t: hit[t]["step"] for t in hit}
        print(f"{opt_name} seed{seed}: reached {reached} final {full:.2e}", flush=True)

    print()
    for t in targets:
        rows = {k: v[t] for k, v in records.items() if t in v}
        if len(rows) < 3 * args.seeds:
            print(f"loss {t:g}: only {len(rows)} of {3 * args.seeds} runs reached it")
            if not rows:
                continue
        print(f"loss {t:g}")
        for opt_name in ["sgd", "adam", "muon"]:
            acc = [r["shift_acc"] for (o, _), r in rows.items() if o == opt_name]
            tacc = [r["test_acc"] for (o, _), r in rows.items() if o == opt_name]
            steps = [r["step"] for (o, _), r in rows.items() if o == opt_name]
            if not acc:
                continue
            line = (
                f"  {opt_name:4} shifted acc {np.mean(acc):.3f} [{min(acc):.3f}, {max(acc):.3f}]"
                f"  test acc {np.mean(tacc):.3f}  steps {min(steps)}-{max(steps)}"
            )
            ws = [r["w"] for (o, _), r in rows.items() if o == opt_name and r["w"] is not None]
            if ws:
                ratio = [float(w[: args.k].sum() * args.a / (w[args.k] * args.b)) for w in ws]
                line += f"  robust/spurious score {np.mean(ratio):.3f}"
            print(line)
        for split in ["shift", "test"]:
            within, between = [], []
            for (k1, r1), (k2, r2) in itertools.combinations(rows.items(), 2):
                dist = float((normalized(r1[split]) - normalized(r2[split])).square().mean().sqrt())
                (within if k1[0] == k2[0] else between).append(dist)
            if within and between:
                print(
                    f"  {split:5} distance within {np.mean(within):.3f} between {np.mean(between):.3f}"
                    f"  ratio {np.mean(between) / np.mean(within):.2f}"
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--a", type=float, default=1.0)
    p.add_argument("--b", type=float, default=3.0)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--nuisance", type=int, default=15)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--activation", default="linear", choices=["linear", "relu"])
    p.add_argument("--head", default="shared", choices=["shared", "all"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--targets", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    p.add_argument("--lr-sgd", type=float, default=0.05)
    p.add_argument("--lr-adam", type=float, default=0.003)
    p.add_argument("--lr-muon", type=float, default=0.02)
    p.add_argument("--aux-lr", type=float, default=0.01)
    run(p.parse_args())


if __name__ == "__main__":
    main()
