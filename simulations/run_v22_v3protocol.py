#!/usr/bin/env python3
"""
Driver for simulations/generate_v22_v3protocol.py (Pulse 4.3.2 with the v3 protocol): simulations/run_v3.py unchanged,
with the generator swapped. Same arguments, seed rule, errors file, manifest and --resume checks as run_v3.py; the
manifest's config also records this driver's and the 4.3.2 generator's sha256 (generator_sha256 stays generate_v3.py's,
whose derive() makes the labels). Spontaneous arm only.

Run (Pulse 4.3.2 bindings, anaconda base python):
  PYTHONPATH=~/pulse-install/bin:~/pulse-install/python ~/anaconda3/bin/python simulations/run_v22_v3protocol.py \
      --arm spontaneous --seed 20261010 --n 200 --severity-grid 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40 \
      --pulse-root ~/pulse-install --out data/v3/pilot_v22e_v3.csv --timeseries-dir data/v3/pilot_v22e_v3_ts --workers 8
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_v22_v3protocol as GE  # noqa: E402
import run_v3 as R  # noqa: E402

# module level, so spawned workers (which re-import this file as __mp_main__) get the same swap
R.G3.simulate_patient = GE.simulate_patient
R.G3.V3_DEFAULTS = GE.V3_DEFAULTS                 # --set keys (e.g. v22_schedule) and the manifest's defaults
R.LOCAL_PATCH = ''                                # the 4.4.0 macOS build patch does not apply to 4.3.2
_config = R.config


def config(a):
    c = _config(a)
    c.update(generator_432_sha256=GE.sha256(os.path.join(HERE, 'generate_v22_v3protocol.py')),
             driver_432_sha256=GE.sha256(os.path.abspath(__file__)),
             v3_defaults={k: list(v) if isinstance(v, tuple) else v for k, v in GE.V3_DEFAULTS.items()
                          if k not in GE.NOT_ON_432})
    return c


R.config = config

if __name__ == '__main__':
    if '--arm' in sys.argv and sys.argv[sys.argv.index('--arm') + 1] != 'spontaneous':
        sys.exit('Pulse 4.3.2 runs: --arm spontaneous only')
    R.main()
