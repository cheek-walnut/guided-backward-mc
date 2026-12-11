"""Draw the twilight comparisons from the archived Monte Carlo summaries."""
import argparse
import sys
from pathlib import Path

from audit import (
    MYSTIC_TABLES, RUNS, deep_differences, group, mystic_comparisons, pool, pooled_spectra, read,
)
from gmc.methods import estimator_name


THEMES = {
    'light': {
        'background': '#ffffff', 'text': '#191919', 'muted': '#666666', 'grid': '#e6e6e6',
        'blue': '#257de0',
        'ramp': ('#6398d1', '#4284c8', '#2670b7', '#175a9a', '#10467d', '#0a325d'),
    },
    'dark': {
        'background': '#0d1117', 'text': '#e6edf3', 'muted': '#9da7b3', 'grid': '#2a313a',
        'blue': '#338ced',
        'ramp': ('#b1d7ff', '#92c3f5', '#71afea', '#5599da', '#3c84c8', '#2870ad'),
    },
}
MYSTIC_ANGLES = (93, 96, 99, 102, 105)


def style(theme):
    return {
        'figure.facecolor': theme['background'], 'axes.facecolor': theme['background'],
        'text.color': theme['text'], 'axes.labelcolor': theme['text'],
        'xtick.color': theme['text'], 'ytick.color': theme['text'],
        'axes.edgecolor': theme['muted'], 'grid.color': theme['grid'],
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
        'font.family': 'DejaVu Sans', 'font.size': 10, 'mathtext.fontset': 'dejavusans',
        'lines.linewidth': 1.7, 'lines.markersize': 6, 'legend.frameon': False,
    }


def heading(fig, title, subtitle, theme):
    fig.text(0.06, 0.94, title, fontsize=17, fontweight='bold', va='top')
    fig.text(0.06, 0.87, subtitle, fontsize=10, color=theme['muted'], va='top')


def mystic_figure(fig, comparisons, theme):
    axes = fig.subplots(1, len(MYSTIC_ANGLES), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.17, top=0.67, wspace=0.21)
    heading(fig, 'Agreement with MYSTIC',
            'State A · Bands show ±1σ and ±2σ combined standard error', theme)
    fig.text(0.06, 0.81, 'Weighted mean ± SE and χ²/N against zero difference',
             color=theme['muted'], fontsize=9, va='top')
    for ax, sza, color in zip(axes, MYSTIC_ANGLES, theme['ramp']):
        points, mean, se, chi_per_point = comparisons[sza]
        wave, difference, errors = zip(*sorted(points))
        ax.set_title(f'{sza}°', fontsize=10, pad=22)
        ax.text(0.5, 1.025, f'{mean:+.2f}±{se:.2f}% · χ²/N {chi_per_point:.2f}',
                transform=ax.transAxes, ha='center', va='bottom', fontsize=7.5)
        ax.grid(axis='y')
        for width, opacity in ((2, 0.14), (1, 0.19)):
            bounds = [width * error for error in errors]
            ax.fill_between(wave, [-value for value in bounds], bounds,
                            color='gray', alpha=opacity, linewidth=0)
        ax.axhline(0, color=theme['muted'], lw=1)
        ax.plot(wave, difference, 'o', color=color, markersize=4.25,
                markeredgecolor=theme['background'], markeredgewidth=0.45)
        ax.axhline(mean, xmin=0.90, xmax=0.97, color=theme['text'], lw=1)
        ax.tick_params(labelsize=8)
    axes[0].set(xlim=(350, 885), xticks=(400, 600, 800), ylabel='MYSTIC / MC − 1 (%)')
    fig.text(0.535, 0.075, 'Wavelength (nm)', ha='center')


def deep_figure(fig, deep, theme):
    ax = fig.subplots()
    fig.subplots_adjust(left=0.39, right=0.95, bottom=0.15, top=0.78)
    heading(fig, 'Scattering contributions at 108°',
            'State A · 555.8 nm · Figure 1 view · Whiskers show one standard error', theme)
    fields = {'I': 'Total intensity',
              'high_I': '3+ atmospheric scatterings\nwith or without ground reflection',
              'a3p': '3+ atmospheric scatterings\nwithout ground reflection'}
    rows = [(fields[field], ratio, se) for sza, field, ratio, se in deep if sza == 108]
    names, ratios, errors = zip(*rows)
    y = range(len(rows))
    ax.axvline(0, color=theme['muted'], lw=1)
    ax.errorbar(ratios, y, xerr=errors, fmt='o', color=theme['blue'], ecolor=theme['blue'],
                elinewidth=1, capsize=3, markeredgecolor=theme['background'])
    ax.set(xlim=(-8, 1), ylim=(2.6, -0.6), yticks=y, yticklabels=names,
           xlabel='Unguided / guided − 1 (%)')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=9)
    ax.grid(axis='x')


def efficiency_figure(fig, efficiency, theme):
    ax = fig.subplots()
    fig.subplots_adjust(left=0.24, right=0.82, bottom=0.16, top=0.76)
    heading(fig, 'Sampling efficiency in deep twilight',
            'State A · 555.8 nm · Total intensity in the Figure 1 view', theme)
    names = {'unguided': 'Unguided', 'guided-1pass': 'One-pass guide',
             'guided-5pass': 'Five-pass guide'}
    y = range(len(names))
    for sza, offset, marker, color in [(105, -0.14, 'o', theme['ramp'][0]),
                                       (108, 0.14, 'D', theme['ramp'][-1])]:
        efficiency_at_sza = [efficiency[sza][name] for name in names]
        positions = [n + offset for n in y]
        ax.plot(efficiency_at_sza, positions, marker, color=color,
                markeredgecolor=theme['background'], label=f'{sza}°')
        ax.annotate(f'{sza}°', (efficiency_at_sza[0], positions[0]), xytext=(7, 0),
                    textcoords='offset points', va='center', fontsize=9)
        five_pass = efficiency[sza]['guided-5pass']
        gain = float(format(five_pass / efficiency[sza]['unguided'], '.2g'))
        ax.annotate(f'×{gain:,.0f} vs unguided', (five_pass, positions[-1]), xytext=(7, 0),
                    textcoords='offset points', va='center', fontsize=9, color=theme['text'])
    ax.set(xscale='log', xlim=(0.01, 1600), ylim=(y[-1] + 0.6, -0.6), yticks=y,
           yticklabels=list(names.values()), xlabel=r'Efficiency (CPU s$^{-1}$)')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=9)
    ax.grid()
    ax.legend(ncols=2, title='Solar zenith angle', loc='lower right',
              bbox_to_anchor=(1, 1), borderaxespad=0)


def sampling_efficiency(records):
    result = {}
    for sza, rows in group(records, 'sza'):
        if sza in (105, 108):
            methods = {}
            for row in rows:
                methods.setdefault(estimator_name(row['estimator']), []).append(row)
            result[sza] = {}
            for method, samples in methods.items():
                intensity, se = pool(samples, 'I')
                seconds = sum(float(row['cpu_seconds']) for row in samples)
                result[sza][method] = 1 / ((se / intensity)**2 * seconds)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', type=Path,
                        help='local sosfuse2 v1.10.5 docs/validation directory')
    parser.add_argument('--out', type=Path, default=RUNS.parent / 'docs' / 'figures',
                        help='output directory (default: docs/figures in the source tree; pass --out when running an installed copy)')
    parser.add_argument('--theme', choices=(*THEMES, 'both'), default='both', help='colour theme to draw (default: both)')
    args = parser.parse_args()
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        if exc.name != 'matplotlib':
            raise
        print('Matplotlib is required. Install the plot extra with python -m pip install ".[plot]".',
              file=sys.stderr)
        return 2
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    deep = read(RUNS / 'deep_check.csv')
    plots = [
        ('deep-108', deep_figure, (list(deep_differences(deep)),)),
        ('guide-efficiency', efficiency_figure, (sampling_efficiency(deep),)),
    ]
    if args.validation is None:
        print('No --validation directory supplied. Drawing deep-check figures only.')
    else:
        try:
            tables = {name: read(args.validation / f'{name}.csv') for name in MYSTIC_TABLES}
        except OSError as exc:
            parser.error(str(exc))
        cells = {key: (value, se) for key, value, se, *_ in pooled_spectra(read(RUNS / 'figure1.csv'))}
        comparisons = {}
        for sza, _, points, mean, se in mystic_comparisons(cells, tables):
            chi_per_point = sum((difference / error)**2 for _, difference, error in points) / len(points)
            comparisons[sza] = (points, mean, se, chi_per_point)
        if not all(sza in comparisons for sza in MYSTIC_ANGLES):
            parser.error('The MYSTIC tables need matching wavelengths at all five solar zenith angles.')
        plots.append(('mystic-agreement', mystic_figure, (comparisons,)))

    args.out.mkdir(parents=True, exist_ok=True)
    themes = THEMES if args.theme == 'both' else (args.theme,)
    for mode in themes:
        theme = THEMES[mode]
        with matplotlib.rc_context():
            matplotlib.rcdefaults()
            matplotlib.rcParams.update(style(theme))
            for name, draw, data in plots:
                fig = plt.figure(figsize=(8, 4.5), dpi=200)
                draw(fig, *data, theme)
                fig.savefig(args.out / f'{name}-{mode}.png', metadata={'Software': None})
                plt.close(fig)
    return 0


if __name__ == '__main__':
    sys.exit(main())
