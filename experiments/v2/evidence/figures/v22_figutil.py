"""Helpers for the v2.2 figure ports (fig_failures_before_after_v22.py, fig_model_panels_v22.py).

- sha256(path)                : file hash (inputs are checked against their manifests)
- file_state(path)            : sha256 + size + mtime, to prove a protected file was not touched
- guard_v2_preserved(name)    : refuse to overwrite paper/methods/figures/<name>.{pdf,png} unless the
                                v2 version is preserved in paper/methods/figures/v2/
- layout_check(fig)           : text and legend boxes tested, in display space, against each other,
                                against everything drawn in the same panel (scatter points, lines and
                                error bars sampled every pixel, bars, boxes) and against the other
                                panels. Returns a list of issues (empty list = no overlap found).
                                It complements, and does not replace, looking at the rendered PNG.
"""
import hashlib
import os

import numpy as np
from matplotlib.collections import LineCollection, PathCollection

import figstyle as S

V2_BACKUP = os.path.join(S.FIGDIR, 'v2')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def file_state(path):
    st = os.stat(path)
    return dict(sha256=sha256(path), size=st.st_size, mtime_ns=st.st_mtime_ns)


def guard_v2_preserved(name):
    for ext in ('pdf', 'png'):
        cur = os.path.join(S.FIGDIR, f'{name}.{ext}')
        bak = os.path.join(V2_BACKUP, f'{name}.{ext}')
        if os.path.exists(cur) and not os.path.exists(bak):
            raise SystemExit(f'refusing to overwrite {cur}: its v2 copy {bak} is missing')


def _dense(xy, step=1.0):
    """Points every ~step px along a display-space polyline (segments are straight in display space)."""
    xy = xy[np.isfinite(xy).all(1)]
    if len(xy) < 2:
        return xy
    out = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(int(np.hypot(*(b - a)) / step), 1)
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def layout_check(fig, pad=0.5):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues = []
    tight = [ax.get_tightbbox(r) for ax in fig.axes]
    for ai, ax in enumerate(fig.axes):
        boxes = [(t.get_text().replace('\n', ' '), t.get_window_extent(r)) for t in ax.texts
                 if t.get_visible() and t.get_text()]
        leg = ax.get_legend()
        if leg is not None:
            boxes.append(('<legend>', leg.get_window_extent(r)))
        # text vs text (same panel)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][1].overlaps(boxes[j][1]):
                    issues.append(f'panel {ai}: "{boxes[i][0]}" overlaps "{boxes[j][0]}"')
        # text vs drawn data (same panel)
        pts = []
        for c in ax.collections:
            if isinstance(c, PathCollection) and len(c.get_offsets()):
                pts.append(c.get_offset_transform().transform(np.asarray(c.get_offsets(), float)))
            elif isinstance(c, LineCollection):
                for seg in c.get_segments():
                    if len(seg):
                        pts.append(_dense(c.get_transform().transform(np.asarray(seg, float))))
        for ln in ax.lines:
            xy = np.asarray(ln.get_xydata(), float)
            if not len(xy):
                continue
            d = ln.get_transform().transform(xy)
            pts.append(d[np.isfinite(d).all(1)] if ln.get_linestyle() in ('None', '', ' ') else _dense(d))
        P = np.vstack(pts) if pts else np.empty((0, 2))
        patch_boxes = [p.get_window_extent(r) for p in ax.patches]
        for name, bb in boxes:
            inside = ((P[:, 0] >= bb.x0 - pad) & (P[:, 0] <= bb.x1 + pad) &
                      (P[:, 1] >= bb.y0 - pad) & (P[:, 1] <= bb.y1 + pad))
            if inside.any():
                issues.append(f'panel {ai}: "{name}" covers {int(inside.sum())} drawn data/line points')
            nb = sum(bool(pb.overlaps(bb)) for pb in patch_boxes)
            if nb:
                issues.append(f'panel {ai}: "{name}" overlaps {nb} bar/box patch(es)')
            # text vs other panels (incl. their tick and axis labels)
            for aj, tb in enumerate(tight):
                if aj != ai and tb.overlaps(bb):
                    issues.append(f'panel {ai}: "{name}" overlaps panel {aj}')
    return issues
