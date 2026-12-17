#!/usr/bin/env python3
"""Pre-pilot check (2026-10-24): do extension-block patients (indices 200-209, seeds 20261010 + i) initialise and settle
at entry severity 0.45 / 0.50 in the spontaneous arm (FiO2 0.30)? Init + 600 s settle, then vitals. Output JSON."""
import json, os, sys, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def run(idx):
    sys.path.insert(0, os.path.join(ROOT, 'simulations'))
    import generate_v3 as G3
    P = G3.Pulse440('~/pulse-install-4.4.0'); U = P.U
    os.chdir(os.path.join(P.root, 'bin'))
    sev = (0.45, 0.50)[(idx - 200) % 2]
    pid, prof, l, r = G3.patient_for(G3.load_v22(), idx, 20261010, sev)
    names, drm = P.requests('spontaneous')
    eng = P.PulseEngine(); eng.log_to_console(False)
    eng.set_log_filename(os.path.join(HERE, 'ext_init', f'{pid}.log'))
    pc = P.SEPatientConfiguration(); pc.set_data_root_dir(os.path.join(P.root, 'bin') + '/')
    pt = pc.get_patient(); pt.set_sex(P.eSex.Male if prof.sex == 'male' else P.eSex.Female)
    pt.get_age().set_value(prof.age, U.TimeUnit.yr); pt.get_weight().set_value(prof.weight, U.MassUnit.kg)
    pt.get_height().set_value(prof.height, U.LengthUnit.cm)
    c = pc.get_conditions(); a = c.get_acute_respiratory_distress_syndrome()
    a.get_severity(P.eLung.LeftLung).set_value(l); a.get_severity(P.eLung.RightLung).set_value(r)
    if prof.has_copd:
        cp = c.get_chronic_obstructive_pulmonary_disease(); cp.get_bronchitis_severity().set_value(0.2)
        cp.get_emphysema_severity(P.eLung.LeftLung).set_value(0.3); cp.get_emphysema_severity(P.eLung.RightLung).set_value(0.3)
    if prof.has_pulmonary_fibrosis:
        c.get_pulmonary_fibrosis().get_severity().set_value(0.2)
    ok = eng.initialize_engine(pc, drm)
    out = dict(pid=pid, sev=sev, sex=prof.sex, age=prof.age, bmi=round(prof.weight / (prof.height / 100) ** 2, 1),
               copd=int(prof.has_copd), fibrosis=int(prof.has_pulmonary_fibrosis), init_ok=bool(ok))
    if ok:
        env = P.EnvChange(); ec = env.get_environmental_conditions(); ec.remove_ambient_gasses()
        ec.get_ambient_gas('Nitrogen').get_fraction_amount().set_value(1 - 0.30 - 4e-4)
        ec.get_ambient_gas('Oxygen').get_fraction_amount().set_value(0.30)
        ec.get_ambient_gas('CarbonDioxide').get_fraction_amount().set_value(4e-4)
        eng.process_actions([env]); out['advance_ok'] = bool(eng.advance_time_s(720))
        rr = eng.pull_data(); d = {k: float(rr[i + 1]) for i, k in enumerate(names)}
        out.update({k: round(d[k], 3) for k in ('pao2', 'paco2', 'ph', 'rr', 'spo2', 'hr', 'map')})
    return out


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'ext_init'), exist_ok=True)
    mp.set_start_method('spawn', force=True)
    with mp.Pool(4) as p:
        res = p.map(run, range(200, 210))
    json.dump(res, open(os.path.join(HERE, 'ext_severity_init_check.json'), 'w'), indent=1)
    for x in res:
        print(x)
