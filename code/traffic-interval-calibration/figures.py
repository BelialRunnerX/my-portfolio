"""Render two dependency-free vector charts."""
from html import escape

FG, MUTED, GRID, BG = '#102132', '#43586b', '#cdd8e1', '#f6f9fc'
BLUE, GOLD = '#006a88', '#92500f'


class Figure:
    def __init__(self, title, sub, height):
        self.elements = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc">',
                         f'<title id="title">{escape(title)}</title><desc id="desc">{escape(sub)}</desc>',
                         f'<rect width="960" height="{height}" fill="{BG}"/>']
        self.text(36, 49, title, 30, FG, bold=True)
        self.text(36, 78, sub, 15, MUTED)

    def text(self, x, y, value, size=14, color=FG, anchor='start', bold=False):
        self.elements.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="system-ui, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=''):
        self.elements.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def mark(self, x, y, method):
        if method == 'ridge':
            self.elements.append(f'<circle cx="{x:g}" cy="{y:g}" r="5" fill="{BLUE}"/>')
        else:
            self.elements.append(f'<rect x="{x-4.5:g}" y="{y-4.5:g}" width="9" height="9" rx="1" fill="{GOLD}"/>')

    def save(self, path):
        path.write_text('\n'.join(self.elements + ['</svg>'])+'\n', encoding='utf-8')


def scale(p):
    return 270 + (p-.4)*830


def axis(fig, bottom):
    for p in (.4, .5, .6, .7, .8, .9, 1.):
        x = scale(p)
        fig.text(x, 119, f'{p:.0%}', 13, MUTED, 'middle', p == .9)
        fig.line(x, 129, x, bottom, MUTED if p == .9 else GRID,
                 1.4 if p == .9 else 1, '4 4' if p == .9 else '')
    fig.text(835, 119, 'Mean width', 13, MUTED, bold=True)
    fig.text(835, 136, '(vehicles)', 12, MUTED)


def dot(fig, d, method, y):
    color = BLUE if method == 'ridge' else GOLD
    rate = d['coverage']
    x = scale(rate)
    a, b = [scale(p) for p in d['coverage_ci95']]
    fig.line(a, y, b, y, color, 2)
    fig.mark(x, y, method)
    fig.text(783, y+4, f'{rate:.1%}', 13, color, 'end', True)
    fig.text(880, y+4, f"{d['mean_width']:.0f}", 13, color, 'end')


def legend(fig, y):
    for x, m, label in [(42, 'seasonal', 'Seasonal median'), (195, 'ridge', 'Ridge')]:
        fig.mark(x, y-5, m)
        fig.text(x+13, y, label, 14, MUTED)


def render(results, path):
    f = Figure('Narrower intervals lost coverage after the shift',
               'Synthetic day-ahead counts · All eligible forecasts in each held-out scenario', 464)
    axis(f, 373)
    labels = ('Later, familiar sites', 'Later, new sites', 'Shift, familiar sites', 'Shift, new sites')
    for i, (key, label) in enumerate(zip(results, labels)):
        d = results[key]['all']
        y = 155 + i*59
        f.text(36, y+6, label, 15, FG, bold=True)
        f.text(36, y+25, f"{d['rows']:,} forecasts", 12, MUTED)
        for j, m in enumerate(('seasonal','ridge')):
            dot(f, d[m], m, y+17*j)
        f.line(36, y+36, 920, y+36)
    legend(f, 412)
    f.text(36, 439, 'Dashed: nominal 90%. Whiskers: crossed site/week bootstrap percentiles; diagnostic only.', 13, MUTED)
    f.save(path / 'coverage-by-scenario.svg')

    f = Figure('Forecast-rain and holiday slices covered less',
               'Synthetic day-ahead counts · Ridge only · Held-out familiar intersections', 425)
    axis(f, 331)
    for i, (view, label) in enumerate((('rain_forecast','Rain forecast'), ('dry_forecast','Dry forecast'),
                                      ('holiday','Holiday'), ('not_holiday','Not a holiday'))):
        d = results['reference_seen'][view]
        y = 151 + i*46
        f.text(36, y+5, label, 15, FG, bold=True)
        f.text(36, y+22, f"{d['rows']:,} later rows · {d['weeks_with_rows']} weeks", 12, MUTED)
        dot(f, d['ridge'], 'ridge', y)
        f.line(36, y+31, 920, y+31)
    f.text(36, 367, 'All four rows use one pooled radius; these overlapping slices were not calibrated separately.', 13, MUTED)
    f.text(36, 392, 'Dashed: nominal 90%. Whiskers: crossed site/week bootstrap percentiles; diagnostic only.', 13, MUTED)
    f.save(path / 'coverage-by-regime.svg')
