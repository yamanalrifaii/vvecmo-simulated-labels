#!/usr/bin/env python3
"""
plant.py: for the CO-AUTHOR only (the person who runs the analysis must not see the output key).

Standalone (Python 3, no other files needed). It assigns defects from the menu below to coded runs R01, R02, ...
and writes KEY.json, which says which defect is in which run. Hand KEY.json to Yaman to place, UNOPENED, at
experiments/defects/key/KEY.json, and post the sha256 printed at the end in the team chat (it proves the key was not
changed after the results were in).

Usage:
  python3 plant.py                 interactive: choose entries (ids, comma-separated; repeats allowed), or press Enter
                                   to use every menu entry once; the order is shuffled with a secret random seed
  python3 plant.py --all           every entry once, shuffled
Rules: include at least one clean control; at most 20 runs (each run = 100 simulated patients, about 1.5 h).
"""
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone

# id: (description, extra driver flags, hook spec or None, first patient index)
MENU = {
    'clean_same':        ('clean control, same patients as the defect runs', [], None, 0),
    'clean_new':         ('clean control, 100 different patients', [], None, 100),
    'H1_latent_strong':  ('hidden recovery class heals the lungs at every protocol step (v1 rates)', [],
                          {'type': 'latent_healing', 'strength': 1.0}, 0),
    'H1_latent_mild':    ('as H1 at 30% of the rate', [], {'type': 'latent_healing', 'strength': 0.3}, 0),
    'H2_silent_strong':  ('sweep and FdO2 wean steps silently not applied, all patients', [],
                          {'type': 'silent_actuation', 'prevalence': 1.0}, 0),
    'H2_silent_mild':    ('as H2 in 25% of patients', [], {'type': 'silent_actuation', 'prevalence': 0.25}, 0),
    'H3_stale_strong':   ('gas-off outlet never re-matched to venous blood', ['--gasoff-refresh-s', '0'], None, 0),
    'H3_stale_mild':     ('gas-off outlet re-matched only every 30 min', ['--gasoff-refresh-s', '1800'], None, 0),
    'H4_inputs_strong':  ('patients built from standard files; COPD and fibrosis not applied',
                          ['--patient-model', 'file', '--no-comorbidities'], None, 0),
    'H4_inputs_mild':    ('COPD and fibrosis not applied', ['--no-comorbidities'], None, 0),
    'N1_sign_strong':    ('actuator sign error: each FdO2 wean step f applied as 1.21 - f, all patients', [],
                          {'type': 'fdo2_sign', 'prevalence': 1.0}, 0),
    'N1_sign_mild':      ('as N1 in 25% of patients', [], {'type': 'fdo2_sign', 'prevalence': 0.25}, 0),
    'N2_lag_strong':     ('time offset: every reading reports the vitals of 2 readings earlier', [],
                          {'type': 'reading_lag', 'lag': 2}, 0),
    'N2_lag_mild':       ('time offset of 1 reading', [], {'type': 'reading_lag', 'lag': 1}, 0),
    'N3_unit_strong':    ('unit error: weight passed to the engine in lb, all patients', [],
                          {'type': 'weight_lb', 'prevalence': 1.0}, 0),
    'N3_unit_mild':      ('as N3 in 25% of patients', [], {'type': 'weight_lb', 'prevalence': 0.25}, 0),
}


def main():
    ids = list(MENU)
    if '--all' in sys.argv:
        chosen = ids
    else:
        print('Menu:')
        for i in ids:
            print(f'  {i:18s} {MENU[i][0]}')
        s = input('\nIds to run (comma-separated, repeats allowed), or Enter for every entry once: ').strip()
        chosen = [x.strip() for x in s.split(',') if x.strip()] if s else ids
    bad = [c for c in chosen if c not in MENU]
    if bad:
        sys.exit(f'unknown ids: {bad}')
    if not any(c.startswith('clean') for c in chosen):
        sys.exit('include at least one clean control')
    if len(chosen) > 20:
        sys.exit('at most 20 runs')
    rng = random.Random(int.from_bytes(os.urandom(16), 'big'))      # secret: not recorded
    order = chosen[:]
    rng.shuffle(order)
    key = {'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'runs': {}}
    for n, c in enumerate(order, 1):
        desc, flags, hook, start = MENU[c]
        key['runs'][f'R{n:02d}'] = {'id': c, 'description': desc, 'flags': flags, 'hook': hook, 'start': start}
    text = json.dumps(key, indent=1, sort_keys=True)
    open('KEY.json', 'w').write(text)
    print(f'\nWrote KEY.json with {len(order)} coded runs (R01-R{len(order):02d}).')
    print(f'sha256: {hashlib.sha256(text.encode()).hexdigest()}')
    print('Do not show KEY.json to the person who analyses the runs until they have published the results table.')


if __name__ == '__main__':
    main()
