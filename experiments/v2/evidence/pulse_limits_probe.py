"""Pulse 4.3.2 patient validity-domain probe (F3 evidence).

Run with:  python pulse_limits_probe.py
Each case initialises a fresh Pulse engine in its own spawned process from an
SEPatientConfiguration built with set_sex / age / weight / height (no patient file),
plus an ARDS condition (0.30 per lung) and optional COPD / pulmonary fibrosis conditions
(the severities used by the v2 generator). If initialisation succeeds the engine is
advanced 120 s and HR, PaO2, PaCO2, RR are pulled; the initial patient is read back.
ERROR/WARN/FATAL lines from each engine log are collected.
Output: pulse_limits_results.json (same directory); logs under pulse_limits_logs/.
"""
import json
import multiprocessing as mp
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, 'pulse_limits_logs')
PULSE_BIN = os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'bin') + '/'
PULSE_PY = os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'python')

CASES = [
    # id, sex, age, kg, cm, copd, fibrosis, expectation
    ('male_age80',          'male',   80, 82.0, 178.0, False, False, 'rejected (max age 65)'),
    ('male_age66',          'male',   66, 82.0, 178.0, False, False, 'rejected (max age 65)'),
    ('female_age18',        'female', 18, 68.0, 165.0, False, False, 'ok'),
    ('male_145kg_178cm',    'male',   44, 145.0, 178.0, False, False, 'rejected (BMI 45.8 > 30)'),
    ('female_46kg_165cm',   'female', 44, 46.0, 165.0, False, False, 'warning only (BMI 16.9)'),
    ('female_41kg_165cm',   'female', 44, 41.0, 165.0, False, False, 'rejected (BMI 15.1)'),
    ('male_95kg_205cm',     'male',   44, 95.0, 205.0, False, False, 'ok'),
    ('male_82kg_ards',      'male',   44, 82.0, 178.0, False, False, 'ok (reference)'),
    ('male_82kg_copd',      'male',   44, 82.0, 178.0, True,  False, 'ok, differs from ARDS only'),
    ('female_68kg_fibrosis', 'female', 44, 68.0, 165.0, False, True, 'ok'),
    ('male_82kg_copd_fibrosis', 'male', 44, 82.0, 178.0, True, True, 'vitals identical to +COPD?'),
]
ARDS_SEV = 0.30
COPD_BRONCHITIS, COPD_EMPHYSEMA, FIBROSIS = 0.2, 0.3, 0.2
KEYWORDS = re.compile(r'age|bmi|height|weight|underweight|pediatric|patient|condition|copd|fibrosis',
                      re.IGNORECASE)


def run_case(case):
    cid, sex, age, kg, cm, copd, fib, expect = case
    os.chdir(PULSE_BIN)
    for p in (PULSE_BIN, PULSE_PY):
        if p not in sys.path:
            sys.path.insert(0, p)
    from pulse.engine.PulseEngine import PulseEngine
    from pulse.cdm.patient import SEPatientConfiguration, SEPatient, eSex
    from pulse.cdm.scalars import TimeUnit, MassUnit, LengthUnit, PressureUnit, FrequencyUnit
    from pulse.cdm.physiology import eLungCompartment
    from pulse.cdm.engine import SEDataRequest, SEDataRequestManager

    log_path = os.path.join(LOG_DIR, f'{cid}.log')
    if os.path.exists(log_path):
        os.remove(log_path)
    t0 = time.time()
    out = dict(case_id=cid, sex=sex, age_yr=age, weight_kg=kg, height_cm=cm,
               bmi=round(kg / (cm / 100.0) ** 2, 2), ards_severity_per_lung=ARDS_SEV,
               copd=copd, fibrosis=fib, expectation=expect, log_file=os.path.relpath(log_path, HERE))
    try:
        engine = PulseEngine()
        engine.set_log_filename(log_path)
        engine.log_to_console(False)
        pc = SEPatientConfiguration()
        pc.set_data_root_dir(PULSE_BIN)
        p = pc.get_patient()
        p.set_name(cid)
        p.set_sex(eSex.Male if sex == 'male' else eSex.Female)
        p.get_age().set_value(age, TimeUnit.yr)
        p.get_weight().set_value(kg, MassUnit.kg)
        p.get_height().set_value(cm, LengthUnit.cm)
        ards = pc.get_conditions().get_acute_respiratory_distress_syndrome()
        ards.get_severity(eLungCompartment.LeftLung).set_value(ARDS_SEV)
        ards.get_severity(eLungCompartment.RightLung).set_value(ARDS_SEV)
        if copd:
            c = pc.get_conditions().get_chronic_obstructive_pulmonary_disease()
            c.get_bronchitis_severity().set_value(COPD_BRONCHITIS)
            c.get_emphysema_severity(eLungCompartment.LeftLung).set_value(COPD_EMPHYSEMA)
            c.get_emphysema_severity(eLungCompartment.RightLung).set_value(COPD_EMPHYSEMA)
        if fib:
            pc.get_conditions().get_pulmonary_fibrosis().get_severity().set_value(FIBROSIS)
        dm = SEDataRequestManager([
            SEDataRequest.create_physiology_request('HeartRate', unit=FrequencyUnit.Per_min),
            SEDataRequest.create_physiology_request('ArterialOxygenPressure', unit=PressureUnit.mmHg),
            SEDataRequest.create_physiology_request('ArterialCarbonDioxidePressure', unit=PressureUnit.mmHg),
            SEDataRequest.create_physiology_request('RespirationRate', unit=FrequencyUnit.Per_min),
        ])
        ok = bool(engine.initialize_engine(pc, dm))
        out['initialized'] = ok
        if ok:
            engine.advance_time_s(120)
            r = engine.pull_data()
            vals = [float(v) for v in (r.values() if hasattr(r, 'values') else r)]
            # index 0 is simulation time, then the requests in order
            out['sim_time_s'] = vals[0]
            out['vitals_after_120s'] = dict(HR_bpm=vals[1], PaO2_mmHg=vals[2],
                                            PaCO2_mmHg=vals[3], RR_bpm=vals[4])
            ip = SEPatient()
            engine.get_initial_patient(ip)
            out['initial_patient'] = dict(
                age_yr=ip.get_age().get_value(TimeUnit.yr),
                weight_kg=ip.get_weight().get_value(MassUnit.kg),
                height_cm=ip.get_height().get_value(LengthUnit.cm),
                bmi=(ip.get_body_mass_index().get_value() if ip.has_body_mass_index() else None))
    except Exception as e:  # record, do not crash the pool
        out['initialized'] = out.get('initialized', False)
        out['exception'] = repr(e)
    out['wall_s'] = round(time.time() - t0, 1)
    lines = []
    try:
        with open(log_path, errors='replace') as f:
            for ln in f:
                if re.search(r'\b(ERROR|WARN|WARNING|FATAL)\b', ln):
                    lines.append(ln.rstrip())
    except FileNotFoundError:
        out['log_missing'] = True
    out['error_warn_lines_all'] = lines
    out['error_warn_lines_patient'] = [l for l in lines if KEYWORDS.search(l)]
    return out


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=6, maxtasksperchild=1) as pool:
        results = pool.map(run_case, CASES, chunksize=1)
    a = next((r for r in results if r['case_id'] == 'male_82kg_copd'), None)
    b = next((r for r in results if r['case_id'] == 'male_82kg_copd_fibrosis'), None)
    cmp = None
    if a and b and a.get('vitals_after_120s') and b.get('vitals_after_120s'):
        cmp = {k: dict(copd=a['vitals_after_120s'][k], copd_fibrosis=b['vitals_after_120s'][k],
                       abs_diff=abs(a['vitals_after_120s'][k] - b['vitals_after_120s'][k]))
               for k in a['vitals_after_120s']}
        cmp['all_identical'] = all(v['abs_diff'] == 0.0 for v in cmp.values() if isinstance(v, dict))
    res = dict(pulse_bin=PULSE_BIN, ards_severity_per_lung=ARDS_SEV,
               copd_bronchitis=COPD_BRONCHITIS, copd_emphysema=COPD_EMPHYSEMA, fibrosis=FIBROSIS,
               cases=results, copd_vs_copd_plus_fibrosis=cmp)
    with open(os.path.join(HERE, 'pulse_limits_results.json'), 'w') as f:
        json.dump(res, f, indent=2)
    for r in results:
        print(r['case_id'], 'init=', r['initialized'], r.get('vitals_after_120s'), r.get('initial_patient'),
              r['wall_s'], 's')
        for l in r['error_warn_lines_patient']:
            print('    ', l)


if __name__ == '__main__':
    main()
