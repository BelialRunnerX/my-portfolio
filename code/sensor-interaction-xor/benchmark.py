"""Deterministic benchmark and portable interaction predictor."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = [f"S{i:02}" for i in range(16)]
PAIRS = np.array(list(itertools.combinations(range(len(NAMES)), 2)))
TRUE = (3, 11)
TRUE_IDX = int(np.flatnonzero((PAIRS == TRUE).all(axis=1))[0])
ROWS = 32
REPEATS = 24
PERMS = 99
ROOT = Path(__file__).resolve().parent


def simulate(seed, sessions, sigma, null=False):
    rng = np.random.default_rng(seed)
    shape = (sessions, ROWS, len(NAMES))
    latent = rng.choice([-1., 1.], size=shape)
    y = (latent[..., TRUE[0]] != latent[..., TRUE[1]]).astype(np.int8)
    # Decoy channels share a nuisance factor and all channels drift by session.
    shared = rng.normal(0, .55, (sessions, ROWS, 1))
    drift = rng.normal(0, .35, (sessions, 1, len(NAMES)))
    gain = rng.uniform(.8, 1.2, (sessions, 1, len(NAMES)))
    nuisance = np.ones(len(NAMES))
    nuisance[list(TRUE)] = 0.
    x = gain * latent + shared * nuisance + drift + rng.normal(0, sigma, shape)
    if null:
        y = rng.integers(0, 2, y.shape, dtype=np.int8)
    return x.reshape(-1, len(NAMES)), y.ravel()


def encode(x):
    s = (x >= 0).astype(np.int8)
    return s, 2 * s[:, PAIRS[:, 0]] + s[:, PAIRS[:, 1]]


def mi_from_tables(table):
    p = table / table.sum(axis=(1, 2), keepdims=True)
    expected = p.sum(axis=1, keepdims=True) * p.sum(axis=2, keepdims=True)
    nz = p > 0
    ratio = np.divide(p, expected, out=np.ones_like(p), where=nz)
    return (p * np.log2(ratio)).sum(axis=(1, 2))


def scorer(z, levels):
    n = z.shape[1]
    key = (2 * (z + levels * np.arange(n))).ravel()

    def score(y):
        k = (key.reshape(len(y), n) + y[:, None]).ravel()
        table = np.bincount(k, minlength=2 * levels * n).reshape(n, levels, 2)
        return mi_from_tables(table)
    return score


def perm_test(score, y, rng, use_max=False):
    observed = score(y)
    best = int(np.argmax(observed)) if use_max else 0
    grid = y.reshape(-1, ROWS)
    draws = np.array([score(rng.permuted(grid, axis=1).ravel()) for _ in range(PERMS)])
    def tail(values):
        return float((1 + np.count_nonzero(values >= observed[best] - 1e-12)) / (PERMS + 1))
    return float(observed[best]), tail(draws.max(axis=1) if use_max else draws[:, 0]), tail(draws[:, best])


def metrics(y, p):
    return [float(roc_auc_score(y, p)), float(balanced_accuracy_score(y, p >= .5))]


def trial(sigma, sessions, rep, null=False, models=False):
    a, b, c, d = np.random.SeedSequence([20261128, rep, sessions, int(10*sigma), null]).spawn(4)
    x, y = simulate(a, sessions, sigma, null)
    xt, yt = simulate(b, 16, sigma, null)
    s, z = encode(x)
    st, zt = encode(xt)
    ds = scorer(z, 4)
    scores = ds(y)
    winner = int(np.argmax(scores))
    holds = scorer(zt[:, [winner]], 4)
    disc, pd, naive = perm_test(ds, y, np.random.default_rng(c), use_max=True)
    test, pt, _ = perm_test(holds, yt, np.random.default_rng(d))
    selected = PAIRS[winner]
    abs_r = abs(np.corrcoef(x.T, y)[-1, :-1])
    marginal = scorer(s, 2)(y)
    row = dict(sigma=sigma, sessions=sessions, rows=len(y), repeat=rep, null=null,
               pair=" × ".join(NAMES[i] for i in selected),
               recovered=bool(winner == TRUE_IDX), discover_bits=disc, holdout_bits=test,
               p_uncorrected_winner=naive, p_max=pd, p_holdout=pt, confirmed=pd <= .05 and pt <= .05,
               corr_top=NAMES[int(np.argmax(abs_r))], mi_top=NAMES[int(np.argmax(marginal))],
               corr_signal_top=bool(int(np.argmax(abs_r)) in TRUE),
               mi_signal_top=bool(int(np.argmax(marginal)) in TRUE))
    if not models:
        return row, None, None
    count = np.bincount(z[:, winner], minlength=4)
    prob = (np.bincount(z[:, winner], y, minlength=4) + 1) / (count + 2)
    preds = {"Pair lookup": prob[zt[:, winner]], "Constant": np.full(len(yt), y.mean())}
    for name, model in [
        ("Linear logistic", make_pipeline(StandardScaler(), LogisticRegression())),
        ("Extra Trees", ExtraTreesClassifier(n_estimators=192, min_samples_leaf=4,
                                             max_features=1., random_state=333, n_jobs=1))
    ]:
        preds[name] = model.fit(x, y).predict_proba(xt)[:, 1]
    result = {name: metrics(yt, p) for name, p in preds.items()}
    weights = {"schema": 1, "sensor_order": NAMES, "pair": selected.tolist(),
               "threshold": 0., "probabilities": prob.tolist(), "decision_threshold": .5}
    extra = dict(scores=scores, abs_r=abs_r, marginal=marginal, x=xt, y=yt,
                 predictions=preds, weights=weights)
    return row, result, extra


def limits(k, n):
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return [float(ci.low), float(ci.high)]


def group_bootstrap(y, predictions):
    rng = np.random.default_rng(141)
    rows = np.arange(len(y)).reshape(-1, ROWS)
    values = {name: [] for name in predictions}
    for _ in range(700):
        idx = rows[rng.integers(0, len(rows), len(rows))].ravel()
        for name, pred in predictions.items():
            values[name].append(metrics(y[idx], pred[idx]))
    return {name: np.quantile(data, [.025, .975], axis=0).T.tolist()
            for name, data in values.items()}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    rows = [trial(s, n, r)[0] for s, n, r in
            itertools.product((.2, 1.2, 3.0), (2, 8, 32), range(REPEATS))]
    for r in range(2 * REPEATS):
        rows.append(trial(1.2, 8, r, null=True)[0])
    for row in rows:
        row["confirmed_recovery"] = row["recovered"] and row["confirmed"] and not row["null"]
    cells = []
    for sigma, n in itertools.product((.2, 1.2, 3.0), (2, 8, 32)):
        group = [j for j in rows if not j["null"] and j["sigma"] == sigma and j["sessions"] == n]
        result = {"sigma": sigma, "sessions": n, "n": len(group)}
        for metric in ["recovered", "confirmed_recovery", "corr_signal_top", "mi_signal_top"]:
            k = sum(j[metric] for j in group)
            result[metric] = {"k": k, "interval": limits(k, len(group))}
        cells.append(result)
    nulls = [j for j in rows if j["null"]]
    rates = {}
    for name, count in [("uncorrected_winner", sum(j["p_uncorrected_winner"] <= .05 for j in nulls)),
                        ("discovery_gate", sum(j["p_max"] <= .05 for j in nulls)),
                        ("two_gates", sum(j["confirmed"] for j in nulls))]:
        rates[name] = {"k": count, "interval": limits(count, len(nulls))}
    demo, model_results, detail = trial(1.2, 32, 0, models=True)
    difficult, difficult_models, _ = trial(3.0, 2, 0, models=True)
    intervals = group_bootstrap(detail["y"], detail["predictions"])
    with (output / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(cells=cells, null_control={"n": len(nulls), "rates": rates}, demonstration=demo,
                  hard_case=difficult, hard_models=difficult_models,
                  demonstration_models=model_results, model_cluster_intervals=intervals,
                  demonstration_marginals={
                    NAMES[i]: {"abs_r": float(detail["abs_r"][i]), "mi_bits": float(detail["marginal"][i])}
                    for i in range(len(NAMES))})
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "pair_weights.json").write_text(json.dumps(detail["weights"], indent=2) + "\n")
    with (output / "example.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(NAMES)
        writer.writerows(detail["x"][:8])
    import plots
    plots.draw(output, report, detail)


def predict(weights, input_csv, output_csv):
    w = json.loads(weights.read_text())
    with input_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if w["schema"] != 1 or reader.fieldnames is None or reader.fieldnames != w["sensor_order"]:
            raise ValueError("Expected the 16 saved sensor columns, in order.")
        records = []
        for row in reader:
            if None in row or any(row[name] is None for name in w["sensor_order"]):
                raise ValueError("Incorrect number of fields in sensor row.")
            values = [float(row[name]) for name in w["sensor_order"]]
            if not np.isfinite(values).all():
                raise ValueError("All sensor values must be finite.")
            i, j = w["pair"]
            index = 2 * (values[i] >= w["threshold"]) + (values[j] >= w["threshold"])
            p = w["probabilities"][index]
            records.append((p, int(p >= w["decision_threshold"])))
    with output_csv.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("probability", "prediction"))
        writer.writerows(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    exp = cmds.add_parser("run")
    exp.add_argument("--output", type=Path, default=ROOT / "results")
    pred = cmds.add_parser("predict")
    pred.add_argument("--weights", type=Path, default=ROOT / "results/pair_weights.json")
    pred.add_argument("--input", type=Path, required=True)
    pred.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "run":
        run(args.output)
    else:
        predict(args.weights, args.input, args.output)
