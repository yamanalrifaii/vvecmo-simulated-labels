"""Defect-injection hook for the frozen v2.2 generator (defect-injection experiment, 2026-11-30).

Inactive unless the environment variable ECMO_DEFECT holds a JSON spec. When active, it patches the module
`generate_labeled_dataset` right after it is imported (in every spawned worker, because Python runs sitecustomize at
start-up when this folder is on PYTHONPATH). The frozen generator file itself is never modified; its sha256 in the run
manifest stays cad1829b.

Spec keys (one defect per run; historical defects use the frozen driver's own flags instead of this hook):
  {"type": "fdo2_sign",   "prevalence": p}   actuator sign error: each FdO2 wean step f is applied as 1.21 - f
  {"type": "reading_lag", "lag": k}          time offset: every protocol reading reports the vitals of k readings earlier
  {"type": "weight_lb",   "prevalence": p}   unit error: weight passed to the engine in lb (x 2.2046) instead of kg
`prevalence` is the share of patients affected, chosen deterministically from the patient id (sha256 with a salt).
"""
import hashlib
import importlib.abc
import json
import os
import sys

_SPEC = os.environ.get('ECMO_DEFECT')


def _affected(patient_id, prevalence, salt):
    h = int(hashlib.sha256(f'{salt}:{patient_id}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < prevalence


def _patch(G, spec):
    S = G.PulseSimulator
    kind = spec['type']
    if kind == 'fdo2_sign':
        orig_init, orig_set = S.initialize_patient, S.set_fdo2

        def initialize_patient(self, profile, *a, **k):
            self._defect_on = _affected(profile.patient_id, spec['prevalence'], 'fdo2_sign')
            return orig_init(self, profile, *a, **k)

        def set_fdo2(self, fdo2):
            if not getattr(self, '_defect_on', False):
                return orig_set(self, fdo2)
            ok = orig_set(self, round(1.21 - fdo2, 6))     # the device receives the sign-flipped step ...
            self.ecmo_settings.fdo2 = fdo2                   # ... while the records keep the intended FdO2 (silent)
            return ok
        S.initialize_patient, S.set_fdo2 = initialize_patient, set_fdo2
    elif kind == 'reading_lag':
        orig = S.get_vitals

        def get_vitals(self, *a, **k):
            v = orig(self, *a, **k)
            if sys._getframe(1).f_code.co_name != '_vit':      # only the protocol readings, not stability probes
                return v
            hist = self.__dict__.setdefault('_defect_hist', [])
            hist.append(dict(v))
            old = dict(hist[-1 - spec['lag']] if len(hist) > spec['lag'] else hist[0])
            for key in ('fio2', 'sweep_gas_level', 'fdo2', 'rx_po2', 'rx_pco2', 'current_ards_severity',
                        'ecmo_flow', 'blood_flow'):
                if key in v:
                    old[key] = v[key]                        # settings stay current; only the physiology is late
            return old
        S.get_vitals = get_vitals
    elif kind == 'weight_lb':
        orig = S.initialize_patient

        def initialize_patient(self, profile, *a, **k):
            if not _affected(profile.patient_id, spec['prevalence'], 'weight_lb'):
                return orig(self, profile, *a, **k)
            w = profile.weight
            profile.weight = w * 2.2046
            try:
                return orig(self, profile, *a, **k)
            finally:
                profile.weight = w                                   # the recorded profile keeps kg
        S.initialize_patient = initialize_patient
    elif kind == 'latent_healing':
        # F1-type: a hidden generator variable (the recovery class) heals the lungs at every protocol action, so the
        # trial response and the label both read the latent. v1 per-step rates (slow/medium/fast 0.015/0.05/0.10),
        # spread over the 9 actions of the v2.2 protocol (x strength / 3); deterministic, floor 0.05 per lung.
        rate = {'slow': 0.015, 'medium': 0.05, 'fast': 0.10}
        orig_init = S.initialize_patient

        def initialize_patient(self, profile, left_sev=None, right_sev=None, *a, **k):
            l = profile.initial_ards_severity_left if left_sev is None else left_sev
            r = profile.initial_ards_severity_right if right_sev is None else right_sev
            self._lat = [l, r, rate[profile.recovery_rate] * spec['strength'] / 3.0]
            return orig_init(self, profile, left_sev, right_sev, *a, **k)

        def heal(self):
            l, r, dec = self._lat
            self._lat[:2] = [max(0.05, l - dec), max(0.05, r - dec)]
            self.update_ards_severity(*self._lat[:2])

        for name in ('attach_ecmo', 'set_fdo2', 'set_sweep_gas_level'):
            f0 = getattr(S, name)

            def wrapped(self, *a, _f0=f0, **k):
                ok = _f0(self, *a, **k)
                heal(self)
                return ok
            setattr(S, name, wrapped)
        S.initialize_patient = initialize_patient
    elif kind == 'silent_actuation':
        # F2-type: during the wean, sweep and FdO2 changes are recorded but silently not applied (switch-off still
        # works), so the device keeps full support while the bookkeeping says it is being weaned.
        orig_init, orig_fdo2, orig_sweep = S.initialize_patient, S.set_fdo2, S.set_sweep_gas_level

        def initialize_patient(self, profile, *a, **k):
            self._defect_on = _affected(profile.patient_id, spec['prevalence'], 'silent_actuation')
            return orig_init(self, profile, *a, **k)

        def set_fdo2(self, fdo2):
            if getattr(self, '_defect_on', False):
                self.ecmo_settings.fdo2 = fdo2
                return True
            return orig_fdo2(self, fdo2)

        def set_sweep_gas_level(self, level):
            if getattr(self, '_defect_on', False) and level > 0:
                self.ecmo_settings.sweep_gas_level = level
                return True
            return orig_sweep(self, level)
        S.initialize_patient, S.set_fdo2, S.set_sweep_gas_level = initialize_patient, set_fdo2, set_sweep_gas_level
    else:
        raise ValueError(f'unknown defect type {kind}')


if _SPEC:
    _spec = json.loads(_SPEC)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != 'generate_labeled_dataset':
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, 'find_spec'):
                    continue
                s = f.find_spec(name, path, target)
                if s is not None:
                    real = s.loader

                    class _Loader(importlib.abc.Loader):
                        def create_module(self, spec2):
                            return real.create_module(spec2)

                        def exec_module(self, module):
                            real.exec_module(module)
                            _patch(module, _spec)
                    s.loader = _Loader()
                    return s
            return None
    sys.meta_path.insert(0, _Finder())
