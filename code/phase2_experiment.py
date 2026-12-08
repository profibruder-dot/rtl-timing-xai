"""Phase II: technology-transfer experiment -- OUR RECONSTRUCTION.

The paper's appendix says the training loop and transfer protocol were
truncated, so the protocol below is NOT the author's original.  It was fixed
BEFORE any result was seen (no tuning afterwards):

  source domain : 28nm circuits   (N_SOURCE graphs)
  target domain : 7nm circuits    (N_FINETUNE graphs for adaptation, N_TEST for test)

  B1 RF, trained on 28nm, tested on 7nm            (our guess at the paper's 'Baseline (RF)')
  B2 GNN, trained on 28nm, tested on 7nm           ('Zero-Shot GNN')
  B3 GNN, 28nm pre-train then fine-tuned on 7nm    ('Transfer GNN')
  B4 RF, trained from scratch on the small 7nm set  (extra baseline)
  B5 GNN, trained from scratch on the small 7nm set (extra baseline)
  B6 RF, trained on a large 7nm set                 (extra reference)

Run:  python code/phase2_experiment.py            (5 repeats, ~ minutes on CPU)
      python code/phase2_experiment.py --seeds 0  (one repeat)
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

from phase2_simulator import generate_circuit
from phase2_gnn import AdvancedGNN, to_pyg, fit, predict, mae

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_SOURCE, N_FINETUNE, N_TEST, N_LARGE_7NM = 400, 40, 200, 400
PRETRAIN_EPOCHS, FINETUNE_EPOCHS, SCRATCH_EPOCHS, LR = 60, 100, 100, 1e-3


def make_set(tech, n, start_seed):
    """n circuits with distinct seeds -> (pyg graphs, flat features, targets)."""
    cs = [generate_circuit(50, tech, seed=start_seed + k) for k in range(n)]
    return [to_pyg(c) for c in cs], np.array([c["flat"] for c in cs]), np.array([c["y"] for c in cs])


def rf_mae(Xtr, ytr, Xte, yte, seed):
    rf = RandomForestRegressor(n_estimators=100, random_state=seed).fit(Xtr, ytr)
    return mae(rf.predict(Xte), yte), rf


def one_repeat(r):
    base = 1_000_000 * (r + 1)            # keeps every repeat's circuits distinct
    src_g, src_X, src_y = make_set("28nm", N_SOURCE, base)
    ft_g, ft_X, ft_y = make_set("7nm", N_FINETUNE, base + 100_000)
    te_g, te_X, te_y = make_set("7nm", N_TEST, base + 200_000)
    _, lg_X, lg_y = make_set("7nm", N_LARGE_7NM, base + 300_000)

    res = {}
    res["B1_RF_28nm_to_7nm"], rf1 = rf_mae(src_X, src_y, te_X, te_y, r)
    res["B4_RF_7nm_small"], _ = rf_mae(ft_X, ft_y, te_X, te_y, r)
    res["B6_RF_7nm_large"], _ = rf_mae(lg_X, lg_y, te_X, te_y, r)

    torch_seed = 100 + r
    # B2 / B3: pre-train on 28nm, evaluate zero-shot, then fine-tune on 7nm.
    torch.manual_seed(torch_seed)
    gnn = AdvancedGNN()
    fit(gnn, src_g, PRETRAIN_EPOCHS, LR, seed=torch_seed)
    res["B2_GNN_zero_shot"] = mae(predict(gnn, te_g), te_y)
    fit(gnn, ft_g, FINETUNE_EPOCHS, LR, seed=torch_seed + 1)
    res["B3_GNN_transfer"] = mae(predict(gnn, te_g), te_y)
    # B5: same architecture, no pre-training.
    torch.manual_seed(torch_seed + 2)
    scratch = AdvancedGNN()
    fit(scratch, ft_g, SCRATCH_EPOCHS, LR, seed=torch_seed + 2)
    res["B5_GNN_7nm_small"] = mae(predict(scratch, te_g), te_y)

    # Inference time over the 200 test circuits (model only, median of 5).
    def timeit(fn):
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    res["time_RF_s"] = timeit(lambda: rf1.predict(te_X))
    res["time_GNN_s"] = timeit(lambda: predict(gnn, te_g))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase2_results.json"))
    args = ap.parse_args()

    runs = {}
    for r in args.seeds:
        t0 = time.time()
        runs[str(r)] = one_repeat(r)
        print(f"repeat {r} done in {time.time() - t0:.0f}s:",
              {k: round(v, 4) for k, v in runs[str(r)].items()}, flush=True)
    keys = list(next(iter(runs.values())).keys())
    summary = {k: {"mean": float(np.mean([runs[s][k] for s in runs])),
                   "std": float(np.std([runs[s][k] for s in runs]))} for k in keys}
    red = [(runs[s]["B1_RF_28nm_to_7nm"] - runs[s]["B3_GNN_transfer"]) /
           runs[s]["B1_RF_28nm_to_7nm"] * 100 for s in runs]
    summary["reduction_B3_vs_B1_pct"] = {"mean": float(np.mean(red)), "std": float(np.std(red))}
    print("\nSUMMARY (mean +- std over repeats; MAE in ns, times in s)")
    for k, v in summary.items():
        print(f"  {k:28s} {v['mean']:.4f} +- {v['std']:.4f}")
    with open(args.out, "w") as f:
        json.dump({"protocol": dict(N_SOURCE=N_SOURCE, N_FINETUNE=N_FINETUNE, N_TEST=N_TEST,
                                    N_LARGE_7NM=N_LARGE_7NM, PRETRAIN_EPOCHS=PRETRAIN_EPOCHS,
                                    FINETUNE_EPOCHS=FINETUNE_EPOCHS, SCRATCH_EPOCHS=SCRATCH_EPOCHS, LR=LR),
                   "runs": runs, "summary": summary}, f, indent=2)
