"""Regression test: the current generator in v1 mode (injury_mode='scheduled', ecmo_actuation='v1', protocol 'v1')
reproduces the archived v1 generator byte-for-byte on the synthetic (no-Pulse) path, for 40 patients.
Also checks that frozen/v2 options change only what they should. Run with plain python3 (no Pulse needed)."""
import importlib.util, os, random, re, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, '..', '..', '..', 'simulations')

def load(name, path):
    import importlib.machinery
    loader = importlib.machinery.SourceFileLoader(name, path)   # explicit loader: .bak-v1 has no .py suffix
    spec = importlib.util.spec_from_loader(name, loader)
    m = importlib.util.module_from_spec(spec); loader.exec_module(m); return m

old = load('gen_v1', os.path.join(SIM, 'generate_labeled_dataset.py.bak-v1'))
new = load('gen_cur', os.path.join(SIM, 'generate_labeled_dataset.py'))
assert not old.PULSE_AVAILABLE and not new.PULSE_AVAILABLE, 'run without Pulse on the path (synthetic mode)'

def run(mod, seed, **kw):
    random.seed(seed); np.random.seed(seed)
    ex = mod.generate_single_example(f'VV_{seed:04d}', mod.PulseSimulator(), **kw)
    return mod.flatten_example_to_row(ex)

NEW_COLS = {'injury_mode', 'entry_ards_severity_left', 'entry_ards_severity_right', 'entry_ards_severity',
            'trial_checkpoints_min', 'trial_off_minutes', 'ecmo_actuation', 'protocol'}
mism, extra_bad = 0, set()
for seed in range(1, 41):
    a, b = run(old, seed), run(new, seed)
    extra = set(b) - set(a)
    bad = {c for c in extra - NEW_COLS if not re.search(r'(_(ven|art)_(o2|co2)_conc|_rx_p(o2|co2))$', c)}
    extra_bad |= bad
    for k in a:
        va, vb = a[k], b[k]
        same = (va == vb) or (isinstance(va, float) and isinstance(vb, float) and np.isnan(va) and np.isnan(vb))
        mism += (not same)
fr = run(new, 7, injury_mode='frozen', ecmo_actuation='v2', trial_checkpoints_min=(15, 30, 60, 120))
sev = {round(v, 4) for k, v in fr.items() if k.endswith('_ards_severity') and not k.startswith(('entry', 'initial', 'final'))
       and isinstance(v, float) and not np.isnan(v)}
p1, p2 = run(new, 11), run(new, 11, injury_mode='frozen', ecmo_actuation='v2')
same_profile = all(p1[k] == p2[k] for k in ['age', 'sex', 'etiology', 'days_on_ecmo', 'recovery_rate', 'initial_ards_severity'])
out = {'v1_mode_identical_40_patients': mism == 0, 'n_mismatched_cells': mism, 'unexpected_new_columns': sorted(extra_bad),
       'frozen_mode_single_severity': len(sev) == 1, 'same_seed_same_profile_across_modes': same_profile}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, 'regress_v1_mode.json'), 'w'), indent=1)
sys.exit(0 if (mism == 0 and not extra_bad and len(sev) == 1 and same_profile) else 1)
