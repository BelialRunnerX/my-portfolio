"""Offline synthetic day-ahead traffic count benchmark (Python 3.12)."""
import argparse
from collections import defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path
import random
from statistics import median

SEED = 18291
SEEN, SITES = 20, 28
TRAIN_END, CAL_END, SHIFT, END = 8, 12, 20, 28
ALPHA = .10
HOLIDAYS = {17, 36, 53, 61, 72, 79, 92, 108, 120, 134,
            148, 157, 168, 179, 188, 195}
SLOTS = (6, 8, 11, 14, 17, 21)
COLUMNS = ('week', 'day', 'hour', 'site', 'lanes', 'arterial', 'retail',
           'holiday', 'rain_forecast', 'vehicles')
FEATURES = ('intercept', 'lanes', 'arterial', 'retail', 'weekend',
            'holiday', 'forecast_rain', 'h06', 'h08', 'h11', 'h14', 'h17',
            'arterial_rush', 'lanes_rush', 'weekend_rush', 'retail_midday',
            'holiday_rush', 'forecast_rain_rush')


def generate():
    """No real addresses, measurements, weather forecasts or holidays."""
    rng = random.Random(SEED)
    sites = []
    for _ in range(SITES):
        sites.append((rng.choice((2, 3, 4, 5)), rng.randrange(2),
                      rng.randrange(2), rng.gauss(0, 18),
                      rng.choice((-1, 1)), rng.uniform(.8, 1.25)))
    regional = 0.
    rain = False
    for day in range(END * 7):
        week = day // 7
        regional = .62 * regional + rng.gauss(0, 12)
        # Joint prior-day forecast and realized weather; only forecast is exported.
        rain = rng.random() < (.53 if rain else .23)
        forecast = int(rain if rng.random() < .86 else not rain)
        holiday = int(day in HOLIDAYS)
        weekend = day % 7 >= 5
        for site, (lanes, arterial, retail, offset, zone, sensitivity) in enumerate(sites):
            shock = rng.gauss(0, 9)
            for hour, shape in zip(SLOTS, (5, 78, 28, 43, 83, 0)):
                rush, midday = hour in (8, 17), hour in (11, 14)
                noise = (11 + 9 * rush + 14 * rain + 10 * holiday) * sensitivity
                shift = (28 + 23 * rush + 15 * zone) if week >= SHIFT else 0
                # Shared regional shocks, intersection/day shocks and regime change.
                count = 19 + 24*lanes + 17*arterial + 10*retail + offset
                count += (1 + .23*arterial + .10*(lanes - 3))*shape
                count += -13*weekend - 30*weekend*rush + 19*retail*midday
                count += -13*holiday - 33*holiday*rush - 8*rain - 16*rain*rush
                count += regional + shock + shift + rng.gauss(0, noise)
                yield (week, day, hour, site, lanes, arterial, retail,
                       holiday, forecast, max(0, round(count)))


def write_data(dest):
    dest.mkdir(parents=True, exist_ok=True)
    chunks = defaultdict(list)
    for row in generate():
        chunks[row[0] // 4].append(row)
    for block, rows in chunks.items():
        with (dest / f'weeks-{4*block:02d}-{4*block+3:02d}.csv.gz').open('wb') as raw:
            with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as zipped:
                with io.TextIOWrapper(zipped, newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream, lineterminator='\n')
                    writer.writerow(COLUMNS)
                    writer.writerows(rows)


def read_data(dest):
    for path in sorted(dest.glob('weeks-*.csv.gz')):
        with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            if tuple(next(reader)) != COLUMNS:
                raise ValueError(f'Unexpected columns: {path}')
            for row in reader:
                yield tuple(map(int, row))


def split(row):
    week, _, _, site, *_ = row
    if week < CAL_END:
        if site >= SEEN:
            return 'excluded'
        return 'train' if week < TRAIN_END else 'calibration'
    time = 'reference' if week < SHIFT else 'shifted'
    return time + ('_seen' if site < SEEN else '_unseen')


def features(row):
    _, day, hour, _, lanes, arterial, retail, holiday, forecast = row[:9]
    weekend, rush = day % 7 >= 5, hour in (8, 17)
    return (1, lanes, arterial, retail, weekend, holiday, forecast,
            *(int(hour == h) for h in SLOTS[:-1]), arterial*rush, lanes*rush,
            weekend*rush, retail*(hour in (11, 14)), holiday*rush, forecast*rush)


def group(row):
    return f'{row[2]}:{int(row[1] % 7 >= 5)}'


def ridge(rows, penalty=12.):
    p = len(FEATURES)
    matrix = [[0.0]*(p+1) for _ in range(p)]
    for row in rows:
        x, y = features(row), row[-1]
        for j, value in enumerate(x):
            if not value:
                continue
            for k in range(j, p):
                matrix[j][k] += value*x[k]
            matrix[j][-1] += value*y
    for j in range(p):
        matrix[j][j] += penalty if j else 0
        for k in range(j):
            matrix[j][k] = matrix[k][j]
    # Partial-pivot Gaussian elimination on this small, regularized system.
    for j in range(p):
        pick = max(range(j, p), key=lambda i: abs(matrix[i][j]))
        matrix[j], matrix[pick] = matrix[pick], matrix[j]
        pivot = matrix[j][j]
        matrix[j] = [v/pivot for v in matrix[j]]
        for i in range(j+1, p):
            a = matrix[i][j]
            matrix[i] = [v - a*u for v, u in zip(matrix[i], matrix[j])]
    beta = [0.0]*p
    for j in reversed(range(p)):
        beta[j] = matrix[j][-1] - sum(matrix[j][k]*beta[k] for k in range(j+1, p))
    return beta


def point(model, row, method):
    if method == 'seasonal':
        return model['seasonal'][group(row)]
    if method == 'ridge':
        return max(0, sum(b*x for b, x in zip(model['beta'], features(row))))
    raise ValueError(method)


def radius(scores, alpha=ALPHA):
    k = math.ceil((len(scores)+1)*(1-alpha))
    if not 1 <= k <= len(scores):
        raise ValueError('Calibration too small for a finite conformal radius')
    return sorted(scores)[k-1]


def fit(rows):
    train, cal = [], []
    for row in rows:
        part = split(row)
        if part == 'train':
            train.append(row)
        if part == 'calibration':
            cal.append(row)
    groups = defaultdict(list)
    for row in train:
        groups[group(row)].append(row[-1])
    model = dict(schema=1, alpha=ALPHA, features=FEATURES, beta=ridge(train),
                 seasonal={k: median(v) for k, v in groups.items()})
    model['radius'] = {m: radius([abs(r[-1]-point(model, r, m)) for r in cal])
                       for m in ('seasonal', 'ridge')}
    return model


def interval(model, row, method):
    center = point(model, row, method)
    q = model['radius'][method]
    return center, max(0, center-q), center+q


def predict(model, row):
    if len(row) != 9:
        raise ValueError('Expected nine ordered forecast-time fields, with no target')
    week, day, hour, site, lanes, arterial, retail, holiday, rain = row
    if (any(type(v) is not int for v in row) or day < 0 or week != day // 7
            or hour not in SLOTS or site < 0 or lanes not in (2, 3, 4, 5)
            or any(v not in (0, 1) for v in (arterial, retail, holiday, rain))):
        raise ValueError('Invalid forecast-time fields')
    return {method: dict(zip(('center', 'lower', 'upper'), interval(model, row, method)))
            for method in ('seasonal', 'ridge')}

METHODS = ('seasonal', 'ridge')
CELLS = ('reference_seen', 'reference_unseen', 'shifted_seen', 'shifted_unseen')
SLICES = ('all', 'rain_forecast', 'dry_forecast', 'holiday', 'not_holiday')


def slices(row):
    return ('all', 'rain_forecast' if row[8] else 'dry_forecast',
            'holiday' if row[7] else 'not_holiday')


def block_stats(model, rows):
    # Count, hits, absolute error, width, Winkler, below, above. Two methods
    # share exactly the same forecasts, test rows and bootstrap draw weights.
    out = defaultdict(lambda: [0.]*14)
    for r in rows:
        cell = split(r)
        if cell not in CELLS:
            continue
        values = []
        y = r[-1]
        for m in METHODS:
            center, lo, hi = interval(model, r, m)
            width = hi-lo
            values += [1, int(lo <= y <= hi), abs(y-center), width,
                       width+(2/ALPHA)*max(0, lo-y, y-hi), int(y < lo), int(y > hi)]
        for view in slices(r):
            bucket = out[cell, view, r[0], r[3]]
            for i, value in enumerate(values):
                bucket[i] += value
    return out


def metrics(blocks, weeks, sites, rng, reps=1200):
    totals = [sum(v[i] for v in blocks.values()) for i in range(14)]
    if not totals[0]:
        raise ValueError('Missing test cell or slice')
    samples = [[], [], []]
    # Independently reweight whole weeks and whole sites (crossed bootstrap).
    # All paired forecasts and shared regional weather stay together.
    for _ in range(reps):
        ys = {w: 0 for w in weeks}
        xs = {s: 0 for s in sites}
        for w in rng.choices(weeks, k=len(weeks)):
            ys[w] += 1
        for s in rng.choices(sites, k=len(sites)):
            xs[s] += 1
        n = a = b = 0
        for (w, s), v in blocks.items():
            wt = ys[w]*xs[s]
            n += wt*v[0]
            a += wt*v[1]
            b += wt*v[8]
        if n:
            for sample, value in zip(samples, (a/n, b/n, (b-a)/n)):
                sample.append(value)
    def ci(sample):
        sample = sorted(sample)
        t = len(sample) - 1
        return [sample[round(t*.025)], sample[round(t*.975)]]
    result = {'rows': int(totals[0]), 'weeks_with_rows': len({w for w, s in blocks}),
              'sites_with_rows': len({s for w, s in blocks}),
              'nonempty_bootstrap_draws': len(samples[0]),
              'ridge_minus_seasonal_coverage_ci95': ci(samples[2])}
    labels = ('coverage', 'mae', 'mean_width', 'interval_score', 'below', 'above')
    for i, m in enumerate(METHODS):
        result[m] = {label: totals[7*i+j]/totals[7*i]
                     for j, label in enumerate(labels, 1)}
        result[m]['coverage_ci95'] = ci(samples[i])
    return result


def evaluate(model, rows):
    stats = block_stats(model, rows)
    rng = random.Random(SEED + 1)
    results = {}
    for cell in CELLS:
        weeks = list(range(CAL_END, SHIFT) if cell.startswith('reference')
                     else range(SHIFT, END))
        sites = list(range(SEEN, SITES) if cell.endswith('_unseen') else range(SEEN))
        results[cell] = {}
        for view in SLICES:
            blocks = {(w,s): v for (c,k,w,s), v in stats.items() if (c,k) == (cell,view)}
            results[cell][view] = metrics(blocks, weeks, sites, rng)
    return results


def dump(obj, path):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('generate', 'fit', 'evaluate', 'replay', 'predict'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--row', help='Predict from JSON list: ' + ', '.join(COLUMNS[:-1]))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    modelpath = args.out / 'model.json'
    if args.command in ('generate', 'replay'):
        write_data(args.data)
    if args.command in ('fit', 'replay'):
        dump(fit(read_data(args.data)), modelpath)
    if args.command in ('evaluate', 'replay'):
        from figures import render
        model = json.loads(modelpath.read_text(encoding='utf-8'))
        results = evaluate(model, read_data(args.data))
        dump(results, args.out / 'metrics.json')
        render(results, args.out)
    if args.command == 'predict':
        if not args.row:
            parser.error('predict requires --row')
        model = json.loads(modelpath.read_text(encoding='utf-8'))
        print(json.dumps(predict(model, json.loads(args.row)), indent=2))


if __name__ == '__main__':
    main()
