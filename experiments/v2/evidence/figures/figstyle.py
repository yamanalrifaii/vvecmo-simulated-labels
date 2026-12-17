"""Shared figure style for the methods paper (IEEE two-column).

Palette: categorical slots 1-3 of the dataviz reference palette (blue, orange,
aqua), validated with validate_palette.js on a white surface (all adjacent CVD
Delta E >= 9.2, normal-vision >= 27.6). Convention used in every figure:
  orange  = v1 / defective configuration
  blue    = v2 / corrected configuration
  aqua    = secondary series (e.g. rho = 0, unperturbed labels) when a third identity is needed
Text and chrome use neutral ink, never series colour.

The v2.2 figures call apply_v22() instead of apply(); see "v2.2 print sizes" below.
"""
import io
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
FIGDIR = os.path.join(REPO, 'paper', 'methods', 'figures')
EVID = os.path.join(REPO, 'experiments', 'v2', 'evidence', 'figures')

BLUE = '#2a78d6'     # v2 / corrected
ORANGE = '#eb6834'   # v1 / defective
AQUA = '#1baf7a'
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'

SINGLE = 3.5
DOUBLE = 7.16


def apply():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7.5,
        'axes.labelsize': 7.5,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'axes.edgecolor': AXIS,
        'axes.linewidth': 0.6,
        'axes.labelcolor': INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': GRID,
        'grid.linewidth': 0.5,
        'grid.linestyle': '-',
        'xtick.color': INK2,
        'ytick.color': INK2,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5,
        'ytick.minor.size': 1.5,
        'lines.linewidth': 1.3,
        'lines.markersize': 4,
        'lines.solid_capstyle': 'round',
        'lines.solid_joinstyle': 'round',
        'legend.frameon': False,
        'legend.handlelength': 1.6,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.dpi': 300,
        'figure.dpi': 150,
        'text.color': INK,
    })


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold',
            ha='right', va='bottom', color=INK)


SAVE_PDF = dict(bbox_inches='tight', pad_inches=0.02, dpi=600)


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    pdf = os.path.join(FIGDIR, name + '.pdf')
    png = os.path.join(FIGDIR, name + '.png')
    fig.savefig(pdf, **SAVE_PDF)
    fig.savefig(png, bbox_inches='tight', pad_inches=0.02, dpi=300)
    plt.close(fig)
    return pdf, png


# ---------------- v2.2 print sizes (style review ST01, 2026-10-22) ----------------
# The paper prints the saved PDFs at about 0.87 of their size (Fig. 2 at width 0.75\textwidth, each
# Fig. 3 panel at height 1.5 in). apply_v22() enlarges the source text by about 1/0.87 so that it prints
# at 7.5 pt (tick labels, legends, notes) and 8 pt (axis and panel labels), beside the 8 pt captions.
# fit_saved_size() holds each saved PDF at a fixed page size, so the print scale and the page layout do
# not change; the axes give up the room the larger text needs. apply() is unchanged for the v2 scripts,
# whose figures are preserved in paper/methods/figures/v2/.
PRINT_SCALE = 0.873
TEXT_V22 = round(7.5 / PRINT_SCALE, 1)     # 8.6 pt in the saved file
LABEL_V22 = round(8.0 / PRINT_SCALE, 1)    # 9.2 pt


def apply_v22():
    apply()
    plt.rcParams.update({'font.size': LABEL_V22, 'axes.labelsize': LABEL_V22, 'xtick.labelsize': TEXT_V22,
                         'ytick.labelsize': TEXT_V22, 'legend.fontsize': TEXT_V22})


def pdf_size_pt(fig):
    """(width, height) in pt of the PDF page that save() writes for fig."""
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', **SAVE_PDF)
    m = re.search(rb'/MediaBox \[ *0 0 ([0-9.]+) ([0-9.]+) *\]', buf.getvalue())
    return float(m.group(1)), float(m.group(2))


def fit_saved_size(fig, w_pt=None, h_pt=None, uniform=False, tol=0.05, max_iter=12):
    """Resize fig until save() writes a page of w_pt x h_pt (None leaves that side free) and return the
    page size reached. Text keeps its point size, so only the axes grow or shrink. uniform=True scales
    both figure sides together (for equal-aspect axes) and fits h_pt alone."""
    want = (w_pt, h_pt) if not uniform else (None, h_pt)
    size0 = [float(v) for v in fig.get_size_inches()]
    # Secant steps on the figure size; slope = pt of saved page per inch of figure, one per fitted side
    # (uniform: one shared scale factor k on both sides, fitted on the height).
    x, page, slope = ([1.0] * 2 if uniform else list(size0)), list(pdf_size_pt(fig)), [None, None]
    sides = [i for i in (0, 1) if want[i] is not None]
    for _ in range(max_iter):
        miss = [0.0 if t is None else t - v for v, t in zip(page, want)]
        if all(abs(m) <= tol for m in miss):
            return tuple(page)
        new = list(x)
        for i in sides:
            if abs(miss[i]) > tol:
                new[i] = x[i] * (1.01 if miss[i] > 0 else 0.99) if slope[i] is None else x[i] + miss[i] / slope[i]
        if uniform:
            new[0] = new[1]
        fig.set_size_inches(*([size0[0] * new[0], size0[1] * new[1]] if uniform else new))
        got = list(pdf_size_pt(fig))
        for i in sides:
            if new[i] != x[i]:
                slope[i] = (got[i] - page[i]) / (new[i] - x[i])
                if abs(slope[i]) < 1e-3:
                    raise RuntimeError(f'fit_saved_size: side {i} of the page does not follow the figure size')
        x, page = new, got
    raise RuntimeError(f'fit_saved_size: no fit to {want} pt within {max_iter} steps (reached {page})')
