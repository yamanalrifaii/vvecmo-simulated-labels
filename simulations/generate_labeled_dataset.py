"""
Generate labeled VV-ECMO weaning dataset using Pulse Physiology Engine.

This script creates synthetic patient data for VV-ECMO (veno-venous ECMO)
weaning prediction following the complete clinical weaning protocol. VV-ECMO
provides respiratory support for patients with severe respiratory failure
(ARDS, severe pneumonia, etc.).

COMPLETE VV-ECMO WEANING PROTOCOL:

1. Assessment of Readiness:
   - P/F ratio ≥ 150-200
   - SpO2 ≥ 90%
   - FiO2 ≤ 50%, PEEP ≤ 10 cmH2O
   - Hemodynamic stability (MAP ≥ 65 mmHg)
   - pH > 7.30

2. Blood Flow Reduction:
   - Starting flow: 5.0 L/min
   - Reduce by 0.5 L/min increments
   - Minimum flow: 2.0 L/min
   - 30-minute stabilization between steps
   - Monitor: SpO2, MAP, HR, work of breathing

3. Sweep Gas Reduction (simulated via O2/CO2 concentrations):
   - 100% → 75% → 50% → 25% → 0%
   - 30-minute stabilization between steps
   - Monitor: PaCO2, pH (CO2 clearance)

4. FdO2 Reduction:
   - 100% → 90% → 80% → ... → 21% (room air)
   - 30-minute stabilization between steps
   - Monitor: SpO2, PaO2 (oxygenation)

5. Trial Off ECMO:
   - Blood flow at minimum (2 L/min) to prevent thrombosis
   - Sweep gas OFF (no gas exchange)
   - 2-hour trial with monitoring at 15, 30, 60, 120 minutes
   - Monitor: ABGs, respiratory status, hemodynamics

6. Removal Assessment:
   - All criteria must be met for successful decannulation

Parameters tracked from Pulse (9 direct, 3 manual):
- Direct from Pulse: PaO2, PaCO2, SpO2, pH, MAP, HR, RR, TidalVolume, Compliance
- Manual tracking: FiO2, PEEP, Plateau Pressure
- Sweep gas: Simulated via O2/CO2 concentration manipulation

The key insight: XGBoost learns from the TRAJECTORY of physiological
parameters across ALL protocol phases, not from a hidden "recovery_tendency" variable.

Based on evidence from:
- ELSO Guidelines for VV-ECMO weaning
- Broman et al. (weaning protocols)
- Schmidt et al. (ARDS ECMO outcomes)
- Hermens et al. (hemodynamic stability during weaning)
"""

import sys
import os

# Local Mac paths (dev machine)
for _p in ['/Users/yamanalrifai/pulse-install/bin',
           '/Users/yamanalrifai/pulse-install/python']:
    if os.path.exists(_p):
        sys.path.insert(0, _p)

# Vast.ai paths (remote machine)
for _p in ['/root/pulse-build/install/bin',
           '/root/pulse-build/Innerbuild/src/python',
           '/root/pulse-source/src/python']:
    if os.path.exists(_p):
        sys.path.insert(0, _p)

import os
import csv
import random
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Tuple

# Try to import Pulse - fall back to simulation mode if unavailable
try:
    from pulse.engine.PulseEngine import PulseEngine
    from pulse.cdm.patient import SEPatientConfiguration, SEPatient, eSex
    from pulse.cdm.scalars import (
        FrequencyUnit, PressureUnit, VolumeUnit, VolumePerTimeUnit,
        MassPerVolumeUnit, TimeUnit, MassUnit, LengthUnit
    )
    from pulse.cdm.ecmo import SEECMOSettings, eECMO_CannulationLocation
    from pulse.cdm.ecmo_actions import SEECMOConfiguration
    from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
    from pulse.cdm.physiology import eLungCompartment
    from pulse.cdm.patient_actions import SEAcuteRespiratoryDistressSyndromeExacerbation
    from pulse.cdm.mechanical_ventilator_actions import (
        SEMechanicalVentilatorPressureControl,
        eMechanicalVentilator_PressureControlMode,
    )
    from pulse.cdm.mechanical_ventilator import eSwitch
    from pulse.cdm.environment_actions import SEChangeEnvironmentalConditions
    PULSE_AVAILABLE = True
    print("Pulse engine loaded successfully")
except ImportError as e:
    PULSE_AVAILABLE = False
    print(f"Pulse engine not available: {e}")
    print("Running in simulation mode with synthetic data")


@dataclass
class PatientProfile:
    """Patient demographic and clinical profile for respiratory failure."""
    patient_id: str
    age: int
    weight: float  # kg
    height: float  # cm
    sex: str  # 'male' or 'female'
    bsa: float  # body surface area m²

    # Respiratory condition
    ards_severity: str  # 'mild', 'moderate', 'severe' based on Berlin definition
    etiology: str  # 'pneumonia', 'sepsis', 'trauma', 'aspiration', 'covid'
    days_on_ecmo: int

    # Lung mechanics (simulated)
    lung_compliance: float  # mL/cmH2O (normal ~50-100, ARDS can be <30)
    pf_ratio_baseline: float  # PaO2/FiO2 ratio at baseline

    # Comorbidities affecting recovery
    has_copd: bool
    has_pulmonary_fibrosis: bool

    # Recovery characteristics (observable, not hidden)
    recovery_rate: str  # 'slow', 'medium', 'fast' - determines trajectory
    initial_ards_severity_left: float  # Pulse severity 0-1
    initial_ards_severity_right: float


@dataclass
class VentilatorSettings:
    """Manually tracked ventilator settings for VV-ECMO weaning protocol."""
    fio2: float = 0.6           # Fraction inspired O2 (0.21-1.0)
    peep: float = 10.0          # PEEP (cmH2O)
    plateau_pressure: float = 25.0  # Plateau pressure (cmH2O)

    @property
    def driving_pressure(self) -> float:
        """Calculate driving pressure"""
        return self.plateau_pressure - self.peep


@dataclass
class ECMOProtocolSettings:
    """ECMO parameters for the full weaning protocol."""
    blood_flow: float = 5.0     # L/min (starting flow)
    sweep_gas_level: float = 1.0  # 0.0-1.0 (simulated as fraction)
    fdo2: float = 1.0           # Fraction delivered O2 (simulated)

    # O2/CO2 concentration maps for sweep gas simulation
    # Blood O2 content ~0.20-0.30 mg/mL; post-membrane blood is highly oxygenated
    # Blood CO2 content ~0.35-0.45 mg/mL; post-membrane blood is nearly CO2-free
    O2_CONCENTRATION_MAP = {
        1.0: 0.30,   # Full sweep gas = highly oxygenated post-membrane blood
        0.75: 0.27,  # 75% sweep gas
        0.5: 0.24,   # 50% sweep gas
        0.25: 0.21,  # 25% sweep gas
        0.0: 0.18    # Sweep gas OFF = venous-like O2 (no membrane exchange)
    }

    CO2_CONCENTRATION_MAP = {
        1.0: 0.01,   # Full sweep gas = near-zero CO2 (strong membrane clearance)
        0.75: 0.05,  # 75% sweep gas
        0.5: 0.12,   # 50% sweep gas
        0.25: 0.22,  # 25% sweep gas
        0.0: 0.40    # Sweep gas OFF = venous-like CO2 (no removal)
    }

    def get_o2_concentration(self) -> float:
        """Get O2 concentration for current sweep gas level"""
        levels = sorted(self.O2_CONCENTRATION_MAP.keys())
        if self.sweep_gas_level in self.O2_CONCENTRATION_MAP:
            return self.O2_CONCENTRATION_MAP[self.sweep_gas_level]

        # Linear interpolation
        for i in range(len(levels) - 1):
            if levels[i] <= self.sweep_gas_level <= levels[i+1]:
                lower = levels[i]
                upper = levels[i+1]
                ratio = (self.sweep_gas_level - lower) / (upper - lower)
                return (self.O2_CONCENTRATION_MAP[lower] * (1 - ratio) +
                       self.O2_CONCENTRATION_MAP[upper] * ratio)
        return self.O2_CONCENTRATION_MAP[0.0]

    def get_co2_concentration(self) -> float:
        """Get CO2 concentration for current sweep gas level"""
        levels = sorted(self.CO2_CONCENTRATION_MAP.keys())
        if self.sweep_gas_level in self.CO2_CONCENTRATION_MAP:
            return self.CO2_CONCENTRATION_MAP[self.sweep_gas_level]

        # Linear interpolation
        for i in range(len(levels) - 1):
            if levels[i] <= self.sweep_gas_level <= levels[i+1]:
                lower = levels[i]
                upper = levels[i+1]
                ratio = (self.sweep_gas_level - lower) / (upper - lower)
                return (self.CO2_CONCENTRATION_MAP[lower] * (1 - ratio) +
                       self.CO2_CONCENTRATION_MAP[upper] * ratio)
        return self.CO2_CONCENTRATION_MAP[0.0]


@dataclass
class PhaseData:
    """Respiratory and hemodynamic data for a single phase/timepoint."""
    phase: str  # 'pre_ecmo', 'during_ecmo', 'post_ecmo', 'trial_off'
    ecmo_flow: float  # L/min (0 for pre/post)
    timestamp_s: float

    # ARDS state at this timepoint
    current_ards_severity: float  # 0-1, current lung injury level

    # Oxygenation (primary for VV-ECMO)
    spo2: float  # Arterial oxygen saturation %
    pao2: float  # Arterial oxygen pressure mmHg
    paco2: float  # Arterial CO2 pressure mmHg
    pvo2: float  # Venous oxygen pressure mmHg
    pvco2: float  # Venous CO2 pressure mmHg

    # Respiratory
    respiration_rate: float
    tidal_volume: float  # mL
    fio2: float  # Fraction of inspired O2 (0.21-1.0)

    # Blood chemistry
    blood_ph: float

    # Cardiovascular - Core parameters
    heart_rate: float
    map: float  # Mean Arterial Pressure (mmHg) - target ≥65
    cardiac_output: float  # L/min

    # Derived metrics
    pf_ratio: float  # PaO2/FiO2

    # Cardiovascular - Extended hemodynamic parameters (from weaning criteria)
    cardiac_index: float = 0.0  # L/min/m² - target >2.1-2.2
    cvp: float = 0.0  # Central Venous Pressure (mmHg) - target 8-12
    pcwp: float = 0.0  # Pulmonary Capillary Wedge Pressure (mmHg) - target <18
    pulse_pressure: float = 0.0  # SBP - DBP (mmHg) - target >10-15, increasing
    stroke_volume: float = 0.0  # mL
    ejection_fraction: float = 0.0  # fraction (0-1)
    systolic_bp: float = 0.0  # mmHg
    diastolic_bp: float = 0.0  # mmHg

    # Shunt and oxygen delivery metrics
    shunt_fraction: float = 0.0  # Qs/Qt as percentage (0-100)
    svo2: float = 0.0  # Mixed venous saturation %
    cao2: float = 0.0  # Arterial O2 content (mL O2/dL blood)
    cvo2: float = 0.0  # Venous O2 content (mL O2/dL blood)
    av_o2_diff: float = 0.0  # Arteriovenous O2 difference
    hemoglobin: float = 12.0  # g/dL
    hematocrit: float = 36.0  # %

    # Biochemical markers (from weaning criteria)
    lactate: float = 0.0  # mmol/L - target <2.0
    creatinine: float = 0.0  # mg/dL - target stable/improving

    # Stability flags
    respiratory_stable: bool = False
    hemodynamic_stable: bool = False  # HR and MAP within acceptable range

    # Protocol phase tracking
    sweep_gas_level: float = 1.0  # 0.0-1.0 (simulated fraction)
    fdo2: float = 1.0  # Fraction delivered O2
    protocol_step: str = ''  # 'blood_flow', 'sweep_gas', 'fdo2', 'trial_off'

    # v2: blood gas content in the engine's own units (mg/mL), the anchors of the
    # relative oxygenator model. 0.0 in v1 rows.
    ven_o2_conc: float = 0.0
    ven_co2_conc: float = 0.0
    art_o2_conc: float = 0.0
    art_co2_conc: float = 0.0
    rx_po2: float = 0.0     # v2: prescribed oxygenator outlet PO2 (mmHg) in force at this step
    rx_pco2: float = 0.0    # v2: prescribed oxygenator outlet PCO2 (mmHg)


@dataclass
class LabeledExample:
    """Complete labeled training example for VV-ECMO weaning."""
    patient: PatientProfile
    pre_ecmo: PhaseData
    during_ecmo_steps: List[PhaseData]  # Now includes blood flow, sweep gas, FdO2 phases
    trial_off_steps: List[PhaseData]  # Trial off at 15, 30, 60, 120 min checkpoints
    post_ecmo: PhaseData
    weaning_success: bool
    failure_reason: Optional[str]
    protocol_phase_reached: str = ''  # 'blood_flow', 'sweep_gas', 'fdo2', 'trial_off', 'completed'
    # v2 provenance (defaults reproduce v1 semantics)
    injury_mode: str = 'scheduled'          # 'scheduled' (v1) | 'frozen' (v2)
    entry_ards_severity_left: float = 0.0   # lung injury at trial entry (== initial in v1)
    entry_ards_severity_right: float = 0.0
    trial_checkpoints_min: tuple = (3, 6, 10, 15)  # actual simulated trial-off checkpoints
    ecmo_actuation: str = 'v1'              # 'v1' | 'v2' (see PulseSimulator.ecmo_actuation)
    protocol: str = 'v1'                    # 'v1' (flow ramp -> sweep -> FdO2) | 'elso'
    elso: dict = None                       # ELSO protocol parameters used for this patient


# ── v2: lung injury at trial entry ──────────────────────────────────────────
# In v1 ('scheduled') injury is retired on every protocol step as a linear function
# of a hidden recovery latent (ards = initial - recovery_per_step * step_count), so
# every trajectory delta is a readout of that latent and PaCO2 falls when sweep gas
# is withdrawn. In v2 ('frozen') injury is set ONCE at trial entry and held fixed for
# the whole weaning trial: lungs do not heal over the hours of a trial, so each step
# is the engine's response to the support settings given a fixed injury.
DEFAULT_ENTRY_RETIRE = {'fast': 0.80, 'medium': 0.55, 'slow': 0.25}  # calibrate with pilot

def _entry_severity(profile, injury_mode, entry_retire=None, override=None):
    if injury_mode == 'scheduled':
        return profile.initial_ards_severity_left, profile.initial_ards_severity_right
    if override is not None:
        v = float(override)
        return v, v
    retire = dict(DEFAULT_ENTRY_RETIRE)
    if entry_retire:
        retire.update(entry_retire)
    f = retire[profile.recovery_rate] + random.gauss(0, 0.05)
    f = min(0.95, max(0.0, f))
    return (round(max(0.05, profile.initial_ards_severity_left  * (1 - f)), 3),
            round(max(0.05, profile.initial_ards_severity_right * (1 - f)), 3))


def calculate_bsa(weight: float, height: float) -> float:
    """Calculate body surface area using DuBois formula."""
    return 0.007184 * (weight ** 0.425) * (height ** 0.725)


def po2_to_saturation(po2: float, ph: float = 7.40, pco2: float = 40.0) -> float:
    """
    Convert PO2 to oxygen saturation using Hill equation with Bohr effect.

    Uses a simplified oxygen-hemoglobin dissociation curve.
    The P50 (PO2 at 50% saturation) is adjusted for pH and PCO2.

    Args:
        po2: Partial pressure of oxygen (mmHg)
        ph: Blood pH (affects O2-Hb affinity)
        pco2: Partial pressure of CO2 (mmHg)

    Returns:
        Oxygen saturation as fraction (0-1)
    """
    # Standard P50 is ~26.6 mmHg at pH 7.4, PCO2 40, temp 37°C
    p50_standard = 26.6

    # Bohr effect: acidosis shifts curve right (higher P50, lower affinity)
    # Δlog(P50) ≈ -0.48 × ΔpH (Severinghaus)
    delta_ph = ph - 7.40
    p50 = p50_standard * (10 ** (-0.48 * delta_ph))

    # CO2 effect (Haldane): higher CO2 also shifts curve right
    # Simplified: ~0.1 mmHg shift per mmHg CO2 change
    p50 = p50 * (1 + 0.003 * (pco2 - 40))

    # Hill equation: SO2 = PO2^n / (P50^n + PO2^n)
    # n ≈ 2.7 for hemoglobin (cooperative binding)
    n = 2.7
    if po2 <= 0:
        return 0.0

    saturation = (po2 ** n) / ((p50 ** n) + (po2 ** n))
    return max(0.0, min(1.0, saturation))


def calculate_oxygen_content(
    hb: float,
    saturation: float,
    po2: float
) -> float:
    """
    Calculate blood oxygen content (CxO2).

    CxO2 = (Hb × 1.34 × SxO2) + (0.003 × PxO2)

    Args:
        hb: Hemoglobin concentration (g/dL)
        saturation: Oxygen saturation as fraction (0-1)
        po2: Partial pressure of oxygen (mmHg)

    Returns:
        Oxygen content (mL O2/dL blood)
    """
    # Hüfner's constant: 1.34 mL O2/g Hb (some sources use 1.36-1.39)
    bound_o2 = hb * 1.34 * saturation

    # Dissolved O2: 0.003 mL O2/dL/mmHg (Henry's law)
    dissolved_o2 = 0.003 * po2

    return bound_o2 + dissolved_o2


def calculate_shunt_fraction(
    pao2: float,
    pvo2: float,
    sao2: float,
    fio2: float,
    hb: float = 12.0,
    ph: float = 7.40,
    paco2: float = 40.0,
    pvco2: float = 45.0,
    barometric_pressure: float = 760.0,
    water_vapor_pressure: float = 47.0
) -> float:
    """
    Calculate pulmonary shunt fraction (Qs/Qt) using the shunt equation.

    Qs/Qt = (Cc'O2 - CaO2) / (Cc'O2 - CvO2)

    Where:
    - Cc'O2 = Pulmonary end-capillary O2 content (ideal, assumes equilibrium with alveolar gas)
    - CaO2 = Arterial O2 content
    - CvO2 = Mixed venous O2 content

    Args:
        pao2: Arterial PO2 (mmHg)
        pvo2: Mixed venous PO2 (mmHg)
        sao2: Arterial O2 saturation (fraction 0-1)
        fio2: Fraction of inspired oxygen (0.21-1.0)
        hb: Hemoglobin (g/dL), default 12.0
        ph: Arterial pH
        paco2: Arterial PCO2 (mmHg)
        pvco2: Venous PCO2 (mmHg)
        barometric_pressure: Atmospheric pressure (mmHg), default 760
        water_vapor_pressure: Water vapor pressure at 37°C (mmHg), default 47

    Returns:
        Shunt fraction (Qs/Qt) as fraction (0-1)
    """
    # Calculate alveolar PO2 using simplified alveolar gas equation
    # PAO2 = FiO2 × (Pb - PH2O) - (PaCO2 / RQ)
    # RQ (respiratory quotient) ≈ 0.8
    rq = 0.8
    pao2_alveolar = fio2 * (barometric_pressure - water_vapor_pressure) - (paco2 / rq)

    # Pulmonary end-capillary saturation (Sc'O2)
    # Assumes equilibrium with alveolar gas - should be ~100% at high FiO2
    sc_o2 = po2_to_saturation(pao2_alveolar, ph, paco2)

    # Mixed venous saturation from PvO2
    svo2 = po2_to_saturation(pvo2, ph - 0.03, pvco2)  # Venous pH slightly lower

    # Calculate oxygen contents
    cc_o2 = calculate_oxygen_content(hb, sc_o2, pao2_alveolar)  # End-capillary
    ca_o2 = calculate_oxygen_content(hb, sao2, pao2)            # Arterial
    cv_o2 = calculate_oxygen_content(hb, svo2, pvo2)            # Mixed venous

    # Shunt equation: Qs/Qt = (Cc'O2 - CaO2) / (Cc'O2 - CvO2)
    denominator = cc_o2 - cv_o2
    if denominator <= 0:
        return 0.0  # Avoid division by zero

    shunt = (cc_o2 - ca_o2) / denominator

    # Clamp to valid range (can be slightly negative due to measurement error)
    return max(0.0, min(1.0, shunt))


# Pulse 4.3.2 refuses to initialise patients outside these limits (engine error messages,
# verified locally 2026-10-12): "Maximum age allowed is 65 years"; minimum adult age 18
# ("We do not model pediatrics"); BMI "Maximum BMI allowed is 30 kg/m^2" and a lower bound of
# 16 kg/m^2 ("Severly underweight patients must be modeled by adding/using a condition");
# height "must be between 4.5 and 7.0 ft". Profiles generated with pulse_valid=True stay inside.
PULSE_AGE_RANGE = (18, 65)
PULSE_BMI_RANGE = (16.0, 30.0)


def generate_patient_profile(patient_id: str, pulse_valid: bool = False) -> PatientProfile:
    """
    Generate a random patient profile for respiratory failure.

    Recovery characteristics are derived from clinically meaningful parameters,
    not assigned as a hidden variable.

    pulse_valid=False reproduces v1 exactly (same draws, same RNG stream).
    pulse_valid=True keeps age and BMI inside Pulse 4.3.2's validity limits, because these
    values are now passed to the engine (v1 never passed them, so it never hit the limits):
    age is drawn from PULSE_AGE_RANGE instead of 30-80 (same single randint draw), and
    weight is redrawn from the same sex-specific distribution until BMI is inside
    PULSE_BMI_RANGE (rejection sampling, no pile-up at the bounds).
    """
    sex = random.choice(['male', 'female'])
    age = random.randint(*PULSE_AGE_RANGE) if pulse_valid else random.randint(30, 80)

    # Weight/height based on sex
    if sex == 'male':
        weight = random.gauss(82, 15)
        height = random.gauss(178, 8)
    else:
        weight = random.gauss(68, 12)
        height = random.gauss(165, 7)

    weight = max(50, min(150, weight))
    height = max(150, min(200, height))
    if pulse_valid:
        lo, hi = PULSE_BMI_RANGE
        for _ in range(200):
            if lo <= weight / (height / 100.0) ** 2 <= hi:
                break
            weight = random.gauss(82, 15) if sex == 'male' else random.gauss(68, 12)
            weight = max(50, min(150, weight))
        else:
            # practically unreachable; keep the engine valid rather than fail the patient
            weight = min(max(weight, lo * (height / 100.0) ** 2), hi * (height / 100.0) ** 2)
    bsa = calculate_bsa(weight, height)

    # ARDS severity - biased toward moderate/severe (patients on VV-ECMO rarely have mild ARDS)
    ards_severity = random.choices(
        ['mild', 'moderate', 'severe'],
        weights=[0.15, 0.40, 0.45]
    )[0]

    # Map to Pulse severity values
    # Pulse's cardiovascular model triggers "locked" tachycardia (~177 bpm)
    # when ARDS severity exceeds ~0.45. Cap at 0.40 to avoid this artifact
    # while still representing severe lung disease.
    if ards_severity == 'mild':
        left_sev = random.uniform(0.15, 0.25)
        right_sev = random.uniform(0.10, 0.20)
    elif ards_severity == 'moderate':
        left_sev = random.uniform(0.25, 0.35)
        right_sev = random.uniform(0.20, 0.30)
    else:  # severe
        # Capped at 0.40 to avoid Pulse's locked tachycardia artifact
        left_sev = random.uniform(0.35, 0.40)
        right_sev = random.uniform(0.30, 0.40)

    # Etiology affects recovery rate
    etiology = random.choice(['pneumonia', 'sepsis', 'trauma', 'aspiration', 'covid'])

    # Days on ECMO - extended upper bound to include longer, harder-to-wean cases
    days_on_ecmo = random.randint(5, 30)

    # Recovery rate cohort - derived from clinical factors
    # Younger patients, less severe ARDS, shorter ECMO duration → faster recovery
    recovery_score = 0
    recovery_score += (80 - age) / 50  # Younger = higher score
    recovery_score += {'mild': 0.3, 'moderate': 0.15, 'severe': 0}[ards_severity]
    recovery_score += (30 - days_on_ecmo) / 30 * 0.3  # Shorter duration = higher
    recovery_score += {'trauma': 0.2, 'pneumonia': 0.1, 'covid': 0.05,
                       'aspiration': 0, 'sepsis': -0.1}[etiology]
    recovery_score += random.gauss(0, 0.15)  # Add stochasticity

    # Tightened thresholds so fast recovery requires genuinely good prognosis
    if recovery_score > 0.7:
        recovery_rate = 'fast'
    elif recovery_score > 0.35:
        recovery_rate = 'medium'
    else:
        recovery_rate = 'slow'

    # Lung compliance correlates with recovery potential
    base_compliance = {'mild': 35, 'moderate': 25, 'severe': 18}[ards_severity]
    compliance = base_compliance + random.gauss(0, 5)
    compliance = max(10, min(50, compliance))

    # Baseline P/F ratio (Berlin definition)
    if ards_severity == 'mild':
        pf_ratio = random.uniform(200, 300)
    elif ards_severity == 'moderate':
        pf_ratio = random.uniform(100, 200)
    else:
        pf_ratio = random.uniform(60, 100)

    # Comorbidities - increased rates to reflect real ICU ECMO population
    has_copd = random.random() < 0.28
    has_fibrosis = random.random() < 0.18

    # Comorbidities shift recovery rate down
    if has_copd and recovery_rate == 'fast':
        recovery_rate = 'medium'
    if has_fibrosis:
        recovery_rate = 'slow'

    return PatientProfile(
        patient_id=patient_id,
        age=age,
        weight=round(weight, 1),
        height=round(height, 1),
        sex=sex,
        bsa=round(bsa, 2),
        ards_severity=ards_severity,
        etiology=etiology,
        days_on_ecmo=days_on_ecmo,
        lung_compliance=round(compliance, 1),
        pf_ratio_baseline=round(pf_ratio, 1),
        has_copd=has_copd,
        has_pulmonary_fibrosis=has_fibrosis,
        recovery_rate=recovery_rate,
        initial_ards_severity_left=round(left_sev, 3),
        initial_ards_severity_right=round(right_sev, 3),
    )


class PulseSimulator:
    """Wrapper for Pulse engine simulation for VV-ECMO with gradual lung recovery."""

    def __init__(self):
        self.engine = None
        self.data_mgr = None
        self.ecmo_attached = False
        self.current_flow = 0.0
        self._ecmo_cfg = None
        self.fio2 = 0.5
        self.current_ards_left = 0.0
        self.current_ards_right = 0.0

        # Protocol settings for sweep gas and FdO2 simulation
        self.ecmo_settings = ECMOProtocolSettings()
        self.ventilator = VentilatorSettings()

    def _create_data_requests(self):
        """Create data requests for respiratory, cardiovascular, and biochemical parameters."""
        if not PULSE_AVAILABLE:
            return None

        requests = [
            # Index 0: Time
            # Cardiovascular - Core (indices 1-3)
            SEDataRequest.create_physiology_request("HeartRate", unit=FrequencyUnit.Per_min),  # 1
            SEDataRequest.create_physiology_request("MeanArterialPressure", unit=PressureUnit.mmHg),  # 2
            SEDataRequest.create_physiology_request("CardiacOutput", unit=VolumePerTimeUnit.L_Per_min),  # 3

            # Oxygenation (indices 4-8)
            SEDataRequest.create_physiology_request("OxygenSaturation"),  # 4
            SEDataRequest.create_physiology_request("ArterialOxygenPressure", unit=PressureUnit.mmHg),  # 5
            SEDataRequest.create_physiology_request("ArterialCarbonDioxidePressure", unit=PressureUnit.mmHg),  # 6
            SEDataRequest.create_physiology_request("VenousOxygenPressure", unit=PressureUnit.mmHg),  # 7
            SEDataRequest.create_physiology_request("VenousCarbonDioxidePressure", unit=PressureUnit.mmHg),  # 8

            # Blood chemistry (index 9)
            SEDataRequest.create_physiology_request("BloodPH"),  # 9

            # Respiratory (indices 10-11)
            SEDataRequest.create_physiology_request("RespirationRate", unit=FrequencyUnit.Per_min),  # 10
            SEDataRequest.create_physiology_request("TidalVolume", unit=VolumeUnit.mL),  # 11

            # Hematology (index 12)
            SEDataRequest.create_physiology_request("Hematocrit"),  # 12

            # === Extended Hemodynamic Parameters (from weaning criteria) ===
            # Cardiac Index (index 13) - target >2.1-2.2 L/min/m²
            SEDataRequest.create_physiology_request("CardiacIndex"),  # Already in L/min/m²

            # Central Venous Pressure (index 14) - target 8-12 mmHg
            SEDataRequest.create_physiology_request("MeanCentralVenousPressure", unit=PressureUnit.mmHg),  # 14

            # Pulmonary Capillary Wedge Pressure (index 15) - target <18 mmHg
            SEDataRequest.create_physiology_request("PulmonaryCapillariesWedgePressure", unit=PressureUnit.mmHg),  # 15

            # Pulse Pressure (index 16) - target >10-15 mmHg, should increase with each flow step
            SEDataRequest.create_physiology_request("PulsePressure", unit=PressureUnit.mmHg),  # 16

            # Stroke Volume (index 17) - for cardiac function assessment
            SEDataRequest.create_physiology_request("HeartStrokeVolume", unit=VolumeUnit.mL),  # 17

            # Ejection Fraction (index 18) - cardiac pump function
            SEDataRequest.create_physiology_request("HeartEjectionFraction"),  # 18

            # Blood Pressures for reference (indices 19-20)
            SEDataRequest.create_physiology_request("SystolicArterialPressure", unit=PressureUnit.mmHg),  # 19
            SEDataRequest.create_physiology_request("DiastolicArterialPressure", unit=PressureUnit.mmHg),  # 20

            # === Biochemical Markers ===
            # Lactate (index 21) - target <2 mmol/L (tissue perfusion marker)
            SEDataRequest.create_substance_request("Lactate", "BloodConcentration", unit=MassPerVolumeUnit.mg_Per_L),  # 21

            # Creatinine (index 22) - target stable/improving (renal function)
            SEDataRequest.create_substance_request("Creatinine", "BloodConcentration", unit=MassPerVolumeUnit.mg_Per_L),  # 22

            # v2 actuation: current venous gas content, used to prescribe a true no-exchange
            # circuit (sweep OFF / trial-off) by returning blood with the gas it came in with.
            SEDataRequest.create_liquid_compartment_substance_request(
                "VenaCava", "Oxygen", "Concentration", unit=MassPerVolumeUnit.mg_Per_mL),          # 23
            SEDataRequest.create_liquid_compartment_substance_request(
                "VenaCava", "CarbonDioxide", "Concentration", unit=MassPerVolumeUnit.mg_Per_mL),   # 24
            SEDataRequest.create_liquid_compartment_substance_request(
                "Aorta", "Oxygen", "Concentration", unit=MassPerVolumeUnit.mg_Per_mL),             # 25
            SEDataRequest.create_liquid_compartment_substance_request(
                "Aorta", "CarbonDioxide", "Concentration", unit=MassPerVolumeUnit.mg_Per_mL),      # 26

            # v2.2: O2 fraction of the ambient gas the spontaneously breathing patient inhales.
            # Read back after set_inspired_o2 so a dropped action cannot pass silently.
            SEDataRequest.create_gas_compartment_substance_request("Ambient", "Oxygen", "VolumeFraction"),  # 27
        ]
        return SEDataRequestManager(requests)

    # ── v2 ECMO actuation ───────────────────────────────────────────────────
    # 'v1': attach pushes no gas concentrations (the circuit exchanges nothing until the
    #       first sweep step, so "sweep 100%" is never applied and the flow ramp is inert);
    #       sweep 0% / trial-off prescribe fixed "venous-like" values that in practice still
    #       oxygenate (PaO2 116 -> 408 mmHg observed).
    # 'v2': attach pushes the sweep-100% concentrations so the flow ramp runs on full support
    #       and 75% is a real reduction; sweep 0% and trial-off prescribe the engine's OWN
    #       current venous O2/CO2 so the circuit returns blood unchanged (true no-exchange).
    ecmo_actuation: str = 'v1'
    _ref_k = None            # (k_o2, k_co2): engine dissolved-gas content per mmHg, captured at attach
    _last_prescription = None

    # v2 membrane model. Pulse's ECMO substance "Concentration" is DISSOLVED gas (arterial O2
    # ~0.004 mg/mL, CO2 ~0.055 mg/mL at 40 mmHg), so the oxygenator outlet is specified by
    # partial pressure and converted with the engine's own solubility, read at attachment.
    #   outlet PCO2 = PvCO2 - sweep * (PvCO2 - MEMBRANE_PCO2_MMHG)      sweep gas governs CO2
    #   outlet PO2  = max(PvO2, MEMBRANE_PO2_SLOPE * FdO2 - MEMBRANE_PO2_OFFSET)   FdO2 governs O2
    #   sweep == 0  -> outlet = venous (gas off; circuit returns blood unchanged)
    # Tunable from the driver (--membrane-pco2 / --membrane-po2-slope). Calibrate on the pilot.
    MEMBRANE_PCO2_MMHG = 35.0
    MEMBRANE_PO2_SLOPE = 713.0
    MEMBRANE_PO2_OFFSET = 40.0

    def _gas(self):
        """Current arterial/venous partial pressures (mmHg) and dissolved content (mg/mL)."""
        r = self.engine.pull_data()
        return dict(pao2=float(r[5]), paco2=float(r[6]), pvo2=float(r[7]), pvco2=float(r[8]),
                    ven_o2=float(r[23]), ven_co2=float(r[24]), art_o2=float(r[25]), art_co2=float(r[26]))

    def _prescribe_relative(self, sweep: float, fdo2: float, flow_L_min: float) -> bool:
        """v2 oxygenator: prescribe outlet gas by partial pressure, in the engine's own units."""
        g = self._gas()
        if self._ref_k is None:
            self._ref_k = (g['art_o2'] / max(g['pao2'], 1e-6), g['art_co2'] / max(g['paco2'], 1e-6))
        k_o2, k_co2 = self._ref_k
        if sweep <= 0.0:
            po2, pco2 = g['pvo2'], g['pvco2']
        else:
            pco2 = g['pvco2'] - sweep * (g['pvco2'] - self.MEMBRANE_PCO2_MMHG)
            po2 = max(g['pvo2'], self.MEMBRANE_PO2_SLOPE * fdo2 - self.MEMBRANE_PO2_OFFSET)
        o2, co2 = k_o2 * po2, k_co2 * pco2
        settings = self._ecmo_cfg.get_settings()
        settings.get_transfusion_flow().set_value((flow_L_min * 1000) / 60, VolumePerTimeUnit.mL_Per_s)
        settings.get_substance_concentration("Oxygen").get_concentration().set_value(o2, MassPerVolumeUnit.mg_Per_mL)
        settings.get_substance_concentration("CarbonDioxide").get_concentration().set_value(co2, MassPerVolumeUnit.mg_Per_mL)
        self.engine.process_action(self._ecmo_cfg)
        self._last_prescription = dict(sweep=sweep, fdo2=fdo2, rx_po2=po2, rx_pco2=pco2, o2=o2, co2=co2,
                                       pvo2=g['pvo2'], pvco2=g['pvco2'], k_o2=k_o2, k_co2=k_co2)
        return True

    # v2 patient model. 'file' (v1): StandardMale/StandardFemale.json, so every patient of a
    # sex is the same physiology and only ARDS severity differs. 'profile': the Pulse patient
    # is built from the profile's sex, age, weight and height (Pulse derives the rest), and,
    # if comorbidity_conditions, COPD / pulmonary fibrosis are added as Pulse conditions.
    patient_model: str = 'file'
    comorbidity_conditions: bool = False
    # Severities for the comorbidity conditions. MODELLING CHOICE: no clinical source maps a
    # registry "has COPD" flag to a Pulse severity. These are the values Kitware uses in the
    # Pulse 4.3.2 examples (python/pulse/howto/HowTo_COPD.py: bronchitis 0.2, emphysema 0.3
    # per lung; HowTo_PulmonaryFibrosis.py: severity 0.2).
    COPD_BRONCHITIS_SEVERITY = 0.2
    COPD_EMPHYSEMA_SEVERITY = 0.3
    FIBROSIS_SEVERITY = 0.2

    # v2.2 inspired gas. The spontaneously breathing Pulse patient inhales the environment's
    # ambient gas; Pulse's standard environment (environments/Standard.json) is N2 0.7896,
    # O2 0.21, CO2 4.0e-4. MODELLING CHOICE: supplemental O2 at a set FiO2 is modelled by
    # changing that mixture (CO2 kept at the standard 4.0e-4, N2 the balance), which delivers
    # an exact FiO2 (so P/F stays exact) but no device flow, PEEP or dead-space effect. Pulse's
    # device-level alternative is SESupplementalOxygen (NasalCannula / SimpleMask, flow in L/min).
    # API calls as in Pulse's python/pulse/howto/HowTo_EnvironmentalConditions.py.
    AMBIENT_CO2_FRACTION = 4.0e-4

    def set_inspired_o2(self, fio2: float) -> bool:
        """Deliver FiO2 to the spontaneously breathing patient via the ambient gas mixture."""
        self.fio2 = fio2                       # keep P/F bookkeeping == what is delivered
        if not PULSE_AVAILABLE:
            return True
        try:
            change = SEChangeEnvironmentalConditions()
            change.set_comment(f"Supplemental O2, FiO2 {fio2:.2f}")
            ec = change.get_environmental_conditions()
            ec.remove_ambient_gasses()
            ec.get_ambient_gas("Nitrogen").get_fraction_amount().set_value(1.0 - fio2 - self.AMBIENT_CO2_FRACTION)
            ec.get_ambient_gas("Oxygen").get_fraction_amount().set_value(fio2)
            ec.get_ambient_gas("CarbonDioxide").get_fraction_amount().set_value(self.AMBIENT_CO2_FRACTION)
            self.engine.process_action(change)
            return True
        except Exception as e:                                   # noqa: BLE001
            print(f"Error setting inspired O2: {e}")
            return False

    def read_ambient_o2(self) -> float:
        """O2 fraction the engine is actually delivering as inspired gas (data request 27)."""
        if not PULSE_AVAILABLE:
            return self.fio2
        return float(self.engine.pull_data()[27])

    def initialize_patient(self, profile: PatientProfile,
                           left_sev: float = None, right_sev: float = None) -> bool:
        """Initialize Pulse engine with patient profile and ARDS condition.

        left_sev/right_sev override the profile's initial severities (v2 frozen mode
        initialises the engine directly at the trial-entry injury).
        """
        if left_sev is None:  left_sev  = profile.initial_ards_severity_left
        if right_sev is None: right_sev = profile.initial_ards_severity_right
        if not PULSE_AVAILABLE:
            return True

        try:
            self.engine = PulseEngine()
            self.engine.log_to_console(False)
            self.data_mgr = self._create_data_requests()

            pc = SEPatientConfiguration()
            pulse_data_dir = next(
                (p for p in [
                    "/Users/yamanalrifai/pulse-install/bin/",
                    "/root/pulse-build/install/bin/",
                ] if os.path.exists(p)),
                "/root/pulse-build/install/bin/"
            )
            pc.set_data_root_dir(pulse_data_dir)

            if self.patient_model == 'profile':
                p = pc.get_patient()
                p.set_name(profile.patient_id)
                p.set_sex(eSex.Male if profile.sex == 'male' else eSex.Female)
                p.get_age().set_value(profile.age, TimeUnit.yr)
                p.get_weight().set_value(profile.weight, MassUnit.kg)
                p.get_height().set_value(profile.height, LengthUnit.cm)
            elif profile.sex == 'male':
                pc.set_patient_file("./patients/StandardMale.json")
            else:
                pc.set_patient_file("./patients/StandardFemale.json")

            # Apply initial ARDS condition
            ards = pc.get_conditions().get_acute_respiratory_distress_syndrome()
            ards.get_severity(eLungCompartment.LeftLung).set_value(left_sev)
            ards.get_severity(eLungCompartment.RightLung).set_value(right_sev)
            if self.patient_model == 'profile' and self.comorbidity_conditions:
                if profile.has_copd:
                    copd = pc.get_conditions().get_chronic_obstructive_pulmonary_disease()
                    copd.get_bronchitis_severity().set_value(self.COPD_BRONCHITIS_SEVERITY)
                    copd.get_emphysema_severity(eLungCompartment.LeftLung).set_value(self.COPD_EMPHYSEMA_SEVERITY)
                    copd.get_emphysema_severity(eLungCompartment.RightLung).set_value(self.COPD_EMPHYSEMA_SEVERITY)
                if profile.has_pulmonary_fibrosis:
                    pc.get_conditions().get_pulmonary_fibrosis().get_severity().set_value(self.FIBROSIS_SEVERITY)

            self.current_ards_left = left_sev
            self.current_ards_right = right_sev

            if not self.engine.initialize_engine(pc, self.data_mgr):
                print(f"Failed to initialize engine for {profile.patient_id}")
                return False

            # Stabilize with ARDS
            self.engine.advance_time_s(120)
            return True

        except Exception as e:
            print(f"Error initializing Pulse: {e}")
            return False

    def update_ards_severity(self, new_left: float, new_right: float) -> bool:
        """Update ARDS severity using exacerbation action (can reduce severity too)."""
        if not PULSE_AVAILABLE:
            self.current_ards_left = new_left
            self.current_ards_right = new_right
            return True

        try:
            exacerbation = SEAcuteRespiratoryDistressSyndromeExacerbation()
            exacerbation.get_severity(eLungCompartment.LeftLung).set_value(new_left)
            exacerbation.get_severity(eLungCompartment.RightLung).set_value(new_right)
            self.engine.process_action(exacerbation)

            self.current_ards_left = new_left
            self.current_ards_right = new_right
            return True

        except Exception as e:
            print(f"Error updating ARDS severity: {e}")
            return False

    def attach_ecmo(self, flow: float = 4.0) -> bool:
        """Attach VV-ECMO with specified flow."""
        if not PULSE_AVAILABLE:
            self.ecmo_attached = True
            self.current_flow = flow
            return True

        try:
            self._ecmo_cfg = SEECMOConfiguration()
            settings = self._ecmo_cfg.get_settings()

            settings.set_inflow_location(eECMO_CannulationLocation.InternalJugular)
            settings.set_outflow_location(eECMO_CannulationLocation.InternalJugular)
            settings.get_oxygenator_volume().set_value(500, VolumeUnit.mL)

            flow_mL_s = (flow * 1000) / 60
            settings.get_transfusion_flow().set_value(flow_mL_s, VolumePerTimeUnit.mL_Per_s)
            settings.set_substance_compound("Saline")

            if self.ecmo_actuation == 'v2':
                # Full support from the moment of attachment: capture the arterial reference
                # BEFORE the circuit runs, then prescribe sweep 100% / FdO2 1.0.
                self.ecmo_settings.sweep_gas_level = 1.0
                self.ecmo_settings.fdo2 = 1.0
                self._ref_k = None
                self.ecmo_attached = True
                self.current_flow = flow
                return self._prescribe_relative(1.0, 1.0, flow)

            self.engine.process_action(self._ecmo_cfg)
            self.ecmo_attached = True
            self.current_flow = flow
            return True

        except Exception as e:
            print(f"Error attaching ECMO: {e}")
            return False

    def set_ecmo_flow(self, flow: float) -> bool:
        """Set ECMO flow rate."""
        if not PULSE_AVAILABLE:
            self.current_flow = flow
            return True

        try:
            if self._ecmo_cfg is None:
                return self.attach_ecmo(flow)

            settings = self._ecmo_cfg.get_settings()
            flow_mL_s = (flow * 1000) / 60
            settings.get_transfusion_flow().set_value(flow_mL_s, VolumePerTimeUnit.mL_Per_s)
            self.engine.process_action(self._ecmo_cfg)
            self.current_flow = flow
            if flow == 0:
                self.ecmo_attached = False
            return True

        except Exception as e:
            print(f"Error setting ECMO flow: {e}")
            return False

    def detach_ecmo(self) -> bool:
        """Detach ECMO (set flow to 0)."""
        return self.set_ecmo_flow(0)

    def set_sweep_gas_level(self, level: float) -> bool:
        """
        Set sweep gas level (0.0-1.0) via O2/CO2 concentration simulation.

        Sweep gas is not directly modeled in Pulse, so we simulate its effect
        by adjusting O2 and CO2 concentrations in the ECMO circuit.
        """
        if not PULSE_AVAILABLE:
            self.ecmo_settings.sweep_gas_level = level
            return True

        try:
            if self._ecmo_cfg is None:
                return False

            self.ecmo_settings.sweep_gas_level = level
            if self.ecmo_actuation == 'v2':
                return self._prescribe_relative(level, self.ecmo_settings.fdo2, self.current_flow)
            settings = self._ecmo_cfg.get_settings()

            # Maintain current blood flow
            flow_mL_s = (self.current_flow * 1000) / 60
            settings.get_transfusion_flow().set_value(flow_mL_s, VolumePerTimeUnit.mL_Per_s)

            # Adjust O2/CO2 concentrations to simulate sweep gas effect
            o2_conc = self.ecmo_settings.get_o2_concentration()
            co2_conc = self.ecmo_settings.get_co2_concentration()

            settings.get_substance_concentration("Oxygen").get_concentration().set_value(
                o2_conc, MassPerVolumeUnit.mg_Per_mL
            )
            settings.get_substance_concentration("CarbonDioxide").get_concentration().set_value(
                co2_conc, MassPerVolumeUnit.mg_Per_mL
            )

            self.engine.process_action(self._ecmo_cfg)
            return True

        except Exception as e:
            print(f"Error setting sweep gas level: {e}")
            return False

    def set_fdo2(self, fdo2: float) -> bool:
        """
        Set FdO2 (fraction delivered O2) via O2 concentration adjustment.

        FdO2 affects the oxygenation of blood passing through the ECMO membrane.
        We simulate this by proportionally adjusting the O2 concentration.
        """
        if not PULSE_AVAILABLE:
            self.ecmo_settings.fdo2 = fdo2
            return True

        try:
            if self._ecmo_cfg is None:
                return False

            old_fdo2 = self.ecmo_settings.fdo2
            self.ecmo_settings.fdo2 = fdo2
            if self.ecmo_actuation == 'v2':
                return self._prescribe_relative(self.ecmo_settings.sweep_gas_level, fdo2, self.current_flow)

            settings = self._ecmo_cfg.get_settings()

            # Maintain current blood flow
            flow_mL_s = (self.current_flow * 1000) / 60
            settings.get_transfusion_flow().set_value(flow_mL_s, VolumePerTimeUnit.mL_Per_s)

            # Scale O2 concentration by the CUMULATIVE FdO2 fraction.
            # BUGFIX: this previously used the per-step ratio (fdo2 / old_fdo2),
            # which resets the absolute concentration to base x step-ratio on every
            # call instead of compounding. The FdO2 sweep 1.0 -> 0.21 therefore only
            # ever reached ~70% of baseline O2, never room air. get_o2_concentration()
            # depends on sweep level (not FdO2), so multiplying it by fdo2 directly
            # gives the intended absolute setting.
            base_o2 = self.ecmo_settings.get_o2_concentration()
            scaled_o2 = base_o2 * fdo2

            settings.get_substance_concentration("Oxygen").get_concentration().set_value(
                scaled_o2, MassPerVolumeUnit.mg_Per_mL
            )
            # CO2 remains based on sweep gas level
            settings.get_substance_concentration("CarbonDioxide").get_concentration().set_value(
                self.ecmo_settings.get_co2_concentration(), MassPerVolumeUnit.mg_Per_mL
            )

            self.engine.process_action(self._ecmo_cfg)
            return True

        except Exception as e:
            print(f"Error setting FdO2: {e}")
            return False

    # ── Mechanical ventilation ────────────────────────────────────────────────
    # Grant et al. (2018) wean VV-ECMO only after lung protection is discontinued
    # and the ventilator is titrated up to "use the lungs". Without a ventilator
    # driving the native lungs, reducing oxygenator FdO2 at full ECMO flow drives
    # Pulse into non-physiological bradycardia (HR 12-40 bpm). These methods apply
    # a real Pulse pressure-control ventilator so that native gas exchange exists.

    @staticmethod
    def ideal_body_weight_kg(height_cm: float, sex: str) -> float:
        """Devine formula — used for Grant's mL/kg IBW ventilator targets."""
        inches = height_cm / 2.54
        base = 50.0 if sex == "male" else 45.5
        return max(35.0, base + 2.3 * (inches - 60.0))

    def set_ventilator(self, fio2: float, peep_cmH2O: float,
                       driving_pressure_cmH2O: float, rr_per_min: float,
                       inspiratory_period_s: float = 1.0) -> bool:
        """Apply pressure-control ventilation. `driving_pressure` is above PEEP,
        so peak inspiratory pressure = PEEP + driving pressure."""
        self.fio2 = fio2                       # keep P/F/shunt bookkeeping consistent
        self.ventilator.fio2 = fio2
        self.ventilator.peep = peep_cmH2O
        self.ventilator.plateau_pressure = peep_cmH2O + driving_pressure_cmH2O
        if not PULSE_AVAILABLE:
            return True
        try:
            pc = SEMechanicalVentilatorPressureControl()
            pc.set_connection(eSwitch.On)
            pc.set_mode(eMechanicalVentilator_PressureControlMode.ContinuousMandatoryVentilation)
            pc.get_fraction_inspired_oxygen().set_value(fio2)
            pc.get_positive_end_expired_pressure().set_value(peep_cmH2O, PressureUnit.cmH2O)
            pc.get_inspiratory_pressure().set_value(driving_pressure_cmH2O, PressureUnit.cmH2O)
            pc.get_respiration_rate().set_value(rr_per_min, FrequencyUnit.Per_min)
            pc.get_inspiratory_period().set_value(inspiratory_period_s, TimeUnit.s)
            self.engine.process_action(pc)
            return True
        except Exception as e:                                   # noqa: BLE001
            print(f"Error setting ventilator: {e}")
            return False

    def apply_emprove(self, profile) -> bool:
        """EMPROVE lung protection during ECMO support (Grant Table 2):
        FiO2 <50%, PEEP 10-14 cmH2O, RR 5-7/min, VT kept low by limiting pressure."""
        return self.set_ventilator(fio2=0.5, peep_cmH2O=12.0,
                                   driving_pressure_cmH2O=10.0, rr_per_min=6.0)

    def titrate_ventilator_for_weaning(self, profile) -> bool:
        """Discontinue EMPROVE and 'use the lungs' before ECMO weaning begins
        (Grant Table 3 target ventilator support criteria): FiO2 <50%, PEEP <=10,
        VT 6-8 mL/kg IBW with PIP <30 / Pplateau <25, and RR set for a target
        minute ventilation of ~100 mL/kg IBW."""
        ibw = self.ideal_body_weight_kg(profile.height, profile.sex)
        target_mv_mL = 100.0 * ibw           # ~100 mL/kg IBW per minute
        target_vt_mL = 7.0 * ibw             # midpoint of Grant's 6-8 mL/kg
        rr = max(10.0, min(20.0, target_mv_mL / target_vt_mL))
        # PEEP 10 and driving pressure 15 -> PIP 25 (<30) and plateau <25
        return self.set_ventilator(fio2=0.45, peep_cmH2O=10.0,
                                   driving_pressure_cmH2O=15.0, rr_per_min=rr)

    def configure_trial_off(self) -> bool:
        """
        Configure ECMO for trial off state.

        - Blood flow maintained at minimum (2 L/min) to prevent thrombosis
        - Sweep gas OFF (no gas exchange through membrane)
        - FiO2 reduced to 0.30 to test native lung function
        """
        if not PULSE_AVAILABLE:
            self.current_flow = 2.0
            self.ecmo_settings.sweep_gas_level = 0.0
            return True

        # Reduce FiO2 to test native lung independence
        self.fio2 = 0.30

        try:
            if self._ecmo_cfg is None:
                return False

            self.current_flow = 2.0
            self.ecmo_settings.sweep_gas_level = 0.0
            if self.ecmo_actuation == 'v2':
                return self._prescribe_relative(0.0, self.ecmo_settings.fdo2, 2.0)   # gas off

            settings = self._ecmo_cfg.get_settings()

            # Minimum flow to prevent circuit thrombosis
            flow_mL_s = (2.0 * 1000) / 60
            settings.get_transfusion_flow().set_value(flow_mL_s, VolumePerTimeUnit.mL_Per_s)

            # Sweep gas OFF = venous-like O2/CO2 (no gas exchange)
            settings.get_substance_concentration("Oxygen").get_concentration().set_value(
                self.ecmo_settings.O2_CONCENTRATION_MAP[0.0], MassPerVolumeUnit.mg_Per_mL
            )
            settings.get_substance_concentration("CarbonDioxide").get_concentration().set_value(
                self.ecmo_settings.CO2_CONCENTRATION_MAP[0.0], MassPerVolumeUnit.mg_Per_mL
            )

            self.engine.process_action(self._ecmo_cfg)
            return True

        except Exception as e:
            print(f"Error configuring trial off: {e}")
            return False

    def advance_time(self, seconds: float) -> bool:
        """Advance simulation time."""
        if not PULSE_AVAILABLE:
            return True

        try:
            self.engine.advance_time_s(seconds)
            return True
        except Exception as e:
            print(f"Error advancing time: {e}")
            return False

    def advance_until_stable(
        self,
        max_time_s: float = 300,
        check_interval_s: float = 10,
        threshold_pct: float = 1.0,
        min_stable_checks: int = 3
    ) -> Tuple[bool, float]:
        """
        Advance time until physiological parameters stabilize.

        This monitors key oxygenation and hemodynamic parameters and waits
        until they stop changing significantly (within threshold_pct).

        Args:
            max_time_s: Maximum time to wait for stabilization
            check_interval_s: Time between stability checks
            threshold_pct: Maximum percent change to consider "stable"
            min_stable_checks: Number of consecutive stable checks required

        Returns:
            Tuple of (stabilized: bool, time_elapsed: float)
        """
        if not PULSE_AVAILABLE:
            return True, 0.0

        try:
            # Parameters to monitor for stability
            key_indices = {
                'spo2': 4,      # OxygenSaturation
                'pao2': 5,      # ArterialOxygenPressure
                'hr': 1,        # HeartRate
                'map': 2,       # MeanArterialPressure
            }

            last_values = None
            stable_count = 0
            elapsed = 0.0

            while elapsed < max_time_s:
                self.engine.advance_time_s(check_interval_s)
                elapsed += check_interval_s

                results = self.engine.pull_data()
                current_values = {
                    name: results[idx] for name, idx in key_indices.items()
                }

                if last_values is not None:
                    # Check if all parameters are stable
                    all_stable = True
                    for name, current in current_values.items():
                        last = last_values[name]
                        if last != 0:
                            pct_change = abs((current - last) / last) * 100
                            if pct_change > threshold_pct:
                                all_stable = False
                                break

                    if all_stable:
                        stable_count += 1
                        if stable_count >= min_stable_checks:
                            return True, elapsed
                    else:
                        stable_count = 0

                last_values = current_values

            # Didn't stabilize within max_time
            return False, elapsed

        except Exception as e:
            print(f"Error in advance_until_stable: {e}")
            return False, 0.0

    def get_vitals(self, bsa: float = 1.9) -> dict:
        """
        Get current vital signs from Pulse.

        Args:
            bsa: Body Surface Area (m²) for cardiac index calculation
        """
        if not PULSE_AVAILABLE:
            return None

        try:
            results = self.engine.pull_data()

            # Core cardiovascular (indices 1-3)
            hr = results[1]
            map_val = results[2]
            co = results[3]

            # Oxygenation (indices 4-8)
            spo2 = results[4] * 100  # Convert to percentage
            sao2 = results[4]        # Keep as fraction for shunt calc
            pao2 = results[5]
            paco2 = results[6]
            pvo2 = results[7]
            pvco2 = results[8]

            # Blood chemistry (index 9)
            ph = results[9]

            # Respiratory (indices 10-11)
            rr = results[10]
            tv = results[11]

            # Hematology (index 12)
            hematocrit = results[12]  # Fraction (0-1)

            # Extended hemodynamic parameters (indices 13-20)
            cardiac_index = results[13] / 1000.0  # Convert from mL/min/m² to L/min/m²
            cvp = results[14]  # Central Venous Pressure (mmHg)
            pcwp = results[15]  # Pulmonary Capillary Wedge Pressure (mmHg)
            pulse_pressure = results[16]  # mmHg
            stroke_volume = results[17]  # mL
            ejection_fraction = results[18]  # fraction (0-1)
            systolic_bp = results[19]  # mmHg
            diastolic_bp = results[20]  # mmHg

            # Biochemical markers (indices 21-22)
            lactate_mg_L = results[21]  # mg/L
            # Convert lactate from mg/L to mmol/L (MW of lactate = 90.08 g/mol)
            lactate = lactate_mg_L / 90.08  # mmol/L

            creatinine_mg_L = results[22]  # mg/L

            # v2 gas-content anchors (engine units, mg/mL); 0.0 if the request list is short
            ven_o2_conc = float(results[23]) if len(results) > 26 else 0.0
            ven_co2_conc = float(results[24]) if len(results) > 26 else 0.0
            art_o2_conc = float(results[25]) if len(results) > 26 else 0.0
            art_co2_conc = float(results[26]) if len(results) > 26 else 0.0
            # Convert creatinine from mg/L to mg/dL (standard clinical unit)
            creatinine = creatinine_mg_L / 10.0  # mg/dL

            # Estimate hemoglobin from hematocrit (Hb ≈ Hct / 3)
            hb = hematocrit * 100 / 3.0  # Convert to g/dL

            pf_ratio = pao2 / self.fio2 if self.fio2 > 0 else 0

            # Calculate shunt fraction
            shunt_fraction = calculate_shunt_fraction(
                pao2=pao2,
                pvo2=pvo2,
                sao2=sao2,
                fio2=self.fio2,
                hb=hb,
                ph=ph,
                paco2=paco2,
                pvco2=pvco2
            )

            # Calculate venous saturation for reference
            svo2 = po2_to_saturation(pvo2, ph - 0.03, pvco2)

            # Calculate oxygen content difference (a-v O2 diff)
            cao2 = calculate_oxygen_content(hb, sao2, pao2)
            cvo2 = calculate_oxygen_content(hb, svo2, pvo2)
            av_o2_diff = cao2 - cvo2

            return {
                # Core cardiovascular
                'heart_rate': hr,
                'map': map_val,
                'cardiac_output': co,

                # Oxygenation
                'spo2': spo2,
                'pao2': pao2,
                'paco2': paco2,
                'pvo2': pvo2,
                'pvco2': pvco2,

                # Blood chemistry
                'blood_ph': ph,

                # Respiratory
                'respiration_rate': rr,
                'tidal_volume': tv,
                'fio2': self.fio2,
                'pf_ratio': pf_ratio,

                # ARDS state
                'current_ards_severity': (self.current_ards_left + self.current_ards_right) / 2,

                # Hematology
                'hematocrit': hematocrit * 100,  # As percentage
                'hemoglobin': hb,

                # Shunt and oxygen delivery
                'shunt_fraction': shunt_fraction * 100,  # As percentage
                'svo2': svo2 * 100,  # Venous saturation as percentage
                'cao2': cao2,  # Arterial O2 content (mL/dL)
                'cvo2': cvo2,  # Venous O2 content (mL/dL)
                'av_o2_diff': av_o2_diff,  # Arteriovenous O2 difference

                # Extended hemodynamic parameters (from weaning criteria)
                'cardiac_index': cardiac_index,  # L/min/m² - target >2.1-2.2
                'cvp': cvp,  # mmHg - target 8-12
                'pcwp': pcwp,  # mmHg - target <18
                'pulse_pressure': pulse_pressure,  # mmHg - target >10-15
                'stroke_volume': stroke_volume,  # mL
                'ejection_fraction': ejection_fraction,  # fraction (0-1)
                'systolic_bp': systolic_bp,  # mmHg
                'diastolic_bp': diastolic_bp,  # mmHg

                # Biochemical markers
                'lactate': lactate,  # mmol/L - target <2.0
                'creatinine': creatinine,  # mg/dL - target stable/improving

                # ECMO protocol settings
                'sweep_gas_level': self.ecmo_settings.sweep_gas_level,
                'ven_o2_conc': ven_o2_conc, 'ven_co2_conc': ven_co2_conc,
                'art_o2_conc': art_o2_conc, 'art_co2_conc': art_co2_conc,
                'rx_po2': (self._last_prescription or {}).get('rx_po2', 0.0),
                'rx_pco2': (self._last_prescription or {}).get('rx_pco2', 0.0),
                'fdo2': self.ecmo_settings.fdo2,
            }

        except Exception as e:
            print(f"Error getting vitals: {e}")
            return None


def simulate_vitals_synthetic(
    profile: PatientProfile,
    phase: str,
    ecmo_flow: float,
    current_ards_severity: float,
    sweep_gas_level: float = 1.0,
    fdo2: float = 1.0
) -> dict:
    """
    Generate synthetic vital signs based on current ARDS severity.

    This models physiology based on the CURRENT lung state, not a hidden variable.
    """
    # Current lung function (0 = healthy, 1 = severe ARDS)
    lung_impairment = current_ards_severity

    # FiO2 settings by phase
    if phase == 'pre_ecmo':
        fio2 = 0.9
    elif phase == 'during_ecmo':
        fio2 = 0.5
    else:
        fio2 = 0.4 + lung_impairment * 0.3

    if phase == 'pre_ecmo':
        # Respiratory failure proportional to ARDS severity
        spo2 = 95 - lung_impairment * 15 + random.gauss(0, 2)
        pao2 = 90 - lung_impairment * 50 + random.gauss(0, 5)
        paco2 = 40 + lung_impairment * 15 + random.gauss(0, 3)
        pvo2 = 40 - lung_impairment * 12 + random.gauss(0, 3)
        rr = 14 + lung_impairment * 14 + random.gauss(0, 2)
        tv = 500 - lung_impairment * 150 + random.gauss(0, 30)
        ph = 7.42 - lung_impairment * 0.12 + random.gauss(0, 0.02)

    elif phase == 'during_ecmo':
        # ECMO provides oxygenation support
        # Native lung contribution depends on current ARDS state
        flow_factor = ecmo_flow / 5.0  # Normalized to max flow of 5 L/min

        # Sweep gas effect on gas exchange
        # Full sweep gas (1.0) = maximum gas exchange
        # Zero sweep gas (0.0) = no gas exchange (trial off)
        sweep_factor = sweep_gas_level

        # FdO2 effect on oxygenation
        fdo2_factor = fdo2

        # Combined ECMO support efficacy
        ecmo_efficacy = flow_factor * sweep_factor * fdo2_factor

        # Native lung contribution increases as ECMO support decreases
        # and as lung_impairment decreases (recovery)
        native_lung_contribution = (1.0 - lung_impairment) * (1.0 - ecmo_efficacy * 0.5)

        # ECMO improves oxygenation based on combined efficacy
        ecmo_boost = ecmo_efficacy * 20

        # Total oxygenation = ECMO support + native lung contribution
        total_boost = ecmo_boost + native_lung_contribution * 12

        spo2 = 85 + total_boost - lung_impairment * 3 + random.gauss(0, 1)
        pao2 = 65 + ecmo_efficacy * 50 + native_lung_contribution * 25 - lung_impairment * 15 + random.gauss(0, 5)

        # CO2 clearance primarily depends on sweep gas
        co2_clearance = flow_factor * sweep_factor
        paco2 = 42 - co2_clearance * 8 + lung_impairment * 8 + random.gauss(0, 2)

        pvo2 = 45 + ecmo_efficacy * 25 - lung_impairment * 8 + random.gauss(0, 3)
        rr = 16 - ecmo_efficacy * 4 + lung_impairment * 8 + random.gauss(0, 2)
        tv = 480 + ecmo_efficacy * 60 - lung_impairment * 80 + random.gauss(0, 30)
        ph = 7.40 - lung_impairment * 0.05 + co2_clearance * 0.03 + random.gauss(0, 0.01)

    elif phase == 'trial_off':
        # Trial off: ECMO sweep gas OFF, blood flow at minimum just to prevent thrombosis
        # Patient relies ENTIRELY on native lung function
        # This is essentially the same as post_ecmo but we're still on the ECMO circuit

        # Native lung recovery determines outcomes
        # lung_impairment at this point should be low for successful patients
        native_lung_function = 1.0 - lung_impairment  # Higher = better

        # Similar to post_ecmo but with slightly higher FiO2 support (ventilator still optimized)
        spo2 = 92 + native_lung_function * 6 - lung_impairment * 8 + random.gauss(0, 2)
        pao2 = 80 + native_lung_function * 30 - lung_impairment * 30 + random.gauss(0, 6)
        paco2 = 38 + lung_impairment * 10 - native_lung_function * 3 + random.gauss(0, 2)
        pvo2 = 42 - lung_impairment * 8 + native_lung_function * 5 + random.gauss(0, 3)
        rr = 15 + lung_impairment * 10 - native_lung_function * 3 + random.gauss(0, 2)
        tv = 480 - lung_impairment * 100 + native_lung_function * 50 + random.gauss(0, 30)
        ph = 7.40 - lung_impairment * 0.06 + native_lung_function * 0.02 + random.gauss(0, 0.015)

    else:  # post_ecmo
        # Native lung function only - depends entirely on recovery
        spo2 = 97 - lung_impairment * 12 + random.gauss(0, 2)
        pao2 = 95 - lung_impairment * 45 + random.gauss(0, 8)
        paco2 = 40 + lung_impairment * 12 + random.gauss(0, 3)
        pvo2 = 40 - lung_impairment * 10 + random.gauss(0, 3)
        rr = 14 + lung_impairment * 12 + random.gauss(0, 3)
        tv = 500 - lung_impairment * 150 + random.gauss(0, 40)
        ph = 7.40 - lung_impairment * 0.08 + random.gauss(0, 0.02)

    # Cardiovascular - compensatory responses
    hr = 75 + lung_impairment * 30 + random.gauss(0, 5)
    map_val = 80 - lung_impairment * 10 + random.gauss(0, 5)
    co = 5.5 + lung_impairment * 0.5 + random.gauss(0, 0.3)

    # Extended hemodynamic parameters
    cardiac_index = co / profile.bsa if profile.bsa > 0 else co / 1.9  # L/min/m²

    # CVP increases with volume overload and RV dysfunction (common in severe ARDS)
    cvp = 10 - lung_impairment * 3 + random.gauss(0, 1.5)  # Target 8-12 mmHg

    # PCWP elevated in fluid overload or LV dysfunction
    pcwp = 15 - lung_impairment * 2 + random.gauss(0, 2)  # Target <18 mmHg

    # Pulse pressure decreases with reduced stroke volume
    systolic_bp = map_val + 20 - lung_impairment * 8 + random.gauss(0, 3)
    diastolic_bp = map_val - 15 + lung_impairment * 5 + random.gauss(0, 2)
    pulse_pressure = systolic_bp - diastolic_bp  # Target >10-15 mmHg

    # Stroke volume decreases with impaired cardiac function
    stroke_volume = (co * 1000) / hr if hr > 0 else 70  # mL

    # Ejection fraction typically preserved in VV-ECMO (not VA-ECMO)
    ejection_fraction = 0.55 - lung_impairment * 0.05 + random.gauss(0, 0.03)

    # Biochemical markers
    # Lactate increases with poor tissue perfusion (hypoxia → anaerobic metabolism)
    lactate = 1.5 + lung_impairment * 2.5 + random.gauss(0, 0.3)  # mmol/L - target <2.0

    # Creatinine worsens with prolonged ECMO (renal hypoperfusion, nephrotoxins)
    baseline_creatinine = 0.9 + profile.age / 100 + random.gauss(0, 0.15)
    creatinine = baseline_creatinine + lung_impairment * 0.8  # mg/dL

    pf_ratio = pao2 / fio2 if fio2 > 0 else 0
    pvco2 = 45 + lung_impairment * 10 + random.gauss(0, 3)

    # Clamp values to physiological ranges
    spo2 = max(70, min(100, spo2))
    pao2 = max(40, min(150, pao2))
    paco2 = max(25, min(80, paco2))
    pvo2 = max(20, min(80, pvo2))
    pvco2 = max(35, min(80, pvco2))
    ph = max(7.15, min(7.50, ph))
    hr = max(50, min(150, hr))
    map_val = max(55, min(110, map_val))
    co = max(3.0, min(8.0, co))
    cardiac_index = max(1.5, min(5.0, cardiac_index))
    cvp = max(2, min(20, cvp))
    pcwp = max(4, min(25, pcwp))
    pulse_pressure = max(5, min(80, pulse_pressure))
    systolic_bp = max(80, min(180, systolic_bp))
    diastolic_bp = max(40, min(110, diastolic_bp))
    stroke_volume = max(30, min(120, stroke_volume))
    ejection_fraction = max(0.30, min(0.75, ejection_fraction))
    lactate = max(0.5, min(10.0, lactate))
    creatinine = max(0.5, min(5.0, creatinine))

    # Hematology - ARDS patients often have lower Hb due to critical illness
    hematocrit = 30 + random.gauss(0, 3)  # Typical ICU range 27-33%
    hb = hematocrit / 3.0  # Estimate Hb from Hct

    # Calculate shunt fraction
    sao2 = spo2 / 100.0  # Convert to fraction
    shunt_fraction = calculate_shunt_fraction(
        pao2=pao2,
        pvo2=pvo2,
        sao2=sao2,
        fio2=fio2,
        hb=hb,
        ph=ph,
        paco2=paco2,
        pvco2=pvco2
    )

    # Calculate venous saturation and oxygen contents
    svo2 = po2_to_saturation(pvo2, ph - 0.03, pvco2)
    cao2 = calculate_oxygen_content(hb, sao2, pao2)
    cvo2 = calculate_oxygen_content(hb, svo2, pvo2)
    av_o2_diff = cao2 - cvo2

    return {
        # Core cardiovascular
        'heart_rate': hr,
        'map': map_val,
        'cardiac_output': co,

        # Oxygenation
        'spo2': spo2,
        'pao2': pao2,
        'paco2': paco2,
        'pvo2': pvo2,
        'pvco2': pvco2,

        # Blood chemistry
        'blood_ph': ph,

        # Respiratory
        'respiration_rate': max(10, min(40, rr)),
        'tidal_volume': max(200, min(700, tv)),
        'fio2': fio2,
        'pf_ratio': max(50, min(500, pf_ratio)),

        # ARDS state
        'current_ards_severity': current_ards_severity,

        # Hematology
        'hematocrit': hematocrit,
        'hemoglobin': hb,

        # Shunt and oxygen delivery
        'shunt_fraction': shunt_fraction * 100,  # As percentage
        'svo2': svo2 * 100,  # Venous saturation as percentage
        'cao2': cao2,  # Arterial O2 content (mL/dL)
        'cvo2': cvo2,  # Venous O2 content (mL/dL)
        'av_o2_diff': av_o2_diff,  # Arteriovenous O2 difference

        # Extended hemodynamic parameters
        'cardiac_index': cardiac_index,
        'cvp': cvp,
        'pcwp': pcwp,
        'pulse_pressure': pulse_pressure,
        'stroke_volume': stroke_volume,
        'ejection_fraction': ejection_fraction,
        'systolic_bp': systolic_bp,
        'diastolic_bp': diastolic_bp,

        # Biochemical markers
        'lactate': lactate,
        'creatinine': creatinine,

        # ECMO protocol settings
        'sweep_gas_level': sweep_gas_level,
        'fdo2': fdo2,
    }


def calculate_recovery_per_step(profile: PatientProfile, n_steps: int) -> float:
    """
    Calculate how much ARDS severity decreases per weaning step.

    Returns reduction in severity (0-1) per step.

    Recovery targets (at 2 L/min after 4 steps):
    - Fast: Should reach <0.25 (from any starting severity)
    - Medium: Should reach <0.40 (manageable for weaning)
    - Slow: May remain >0.40 (likely to fail)

    For a severe patient starting at 0.65:
    - Fast needs: (0.65 - 0.25) / 4 = 0.10 per step
    - Medium needs: (0.65 - 0.40) / 4 = 0.0625 per step
    """
    # Recovery rates calibrated to achieve realistic success rates:
    # Target: Fast ~85-90%, Medium ~60-70%, Slow ~25-35%
    # With P/F threshold of 180, patients need final ARDS < ~0.30 to pass
    base_rates = {
        'fast': 0.10,    # ~0.40 total reduction → severe 0.55 → 0.15 (should pass)
        'medium': 0.05,  # ~0.20 total reduction → severe 0.55 → 0.35 (borderline)
        'slow': 0.015,   # ~0.06 total reduction → severe 0.55 → 0.49 (likely fail)
    }

    base_rate = base_rates[profile.recovery_rate]

    # Add day-to-day variance (reduced to 20% to be more predictable)
    rate = base_rate + random.gauss(0, base_rate * 0.2)

    return max(0.01, rate)  # Minimum some recovery


def is_respiratory_stable(vitals: dict, phase: str) -> bool:
    """Determine if patient has stable respiratory status."""
    if phase == 'pre_ecmo':
        return False

    spo2_ok = vitals['spo2'] >= 88
    pao2_ok = vitals['pao2'] >= 55
    paco2_ok = vitals['paco2'] <= 55
    ph_ok = vitals['blood_ph'] >= 7.30

    if phase == 'during_ecmo':
        return spo2_ok and pao2_ok and ph_ok
    else:
        pf_ok = vitals['pf_ratio'] >= 180  # Standard ECMO weaning threshold
        rr_ok = vitals['respiration_rate'] <= 28
        return spo2_ok and pao2_ok and paco2_ok and ph_ok and rr_ok and pf_ok


def is_hemodynamic_stable(vitals: dict) -> bool:
    """Check hemodynamic stability (important during flow reduction).

    Note: HR threshold of 150 bpm aligns with determine_weaning_outcome()
    to avoid double-penalizing patients with slightly elevated HR during
    the physiological stress of a weaning trial.
    """
    hr_ok = 50 <= vitals['heart_rate'] <= 150
    map_ok = vitals['map'] >= 60
    return hr_ok and map_ok


def create_phase_data(
    phase: str,
    ecmo_flow: float,
    timestamp_s: float,
    vitals: dict,
    respiratory_stable: bool = False,
    protocol_step: str = ''
) -> PhaseData:
    """
    Helper function to create PhaseData from vitals dictionary.

    Args:
        phase: 'pre_ecmo', 'during_ecmo', or 'post_ecmo'
        ecmo_flow: ECMO flow rate (L/min)
        timestamp_s: Timestamp in seconds
        vitals: Dictionary of vital signs from get_vitals or simulate_vitals_synthetic
        respiratory_stable: Whether respiratory status is stable

    Returns:
        PhaseData object populated with all parameters
    """
    return PhaseData(
        phase=phase,
        ecmo_flow=ecmo_flow,
        timestamp_s=timestamp_s,
        current_ards_severity=vitals['current_ards_severity'],
        # Oxygenation
        spo2=vitals['spo2'],
        pao2=vitals['pao2'],
        paco2=vitals['paco2'],
        pvo2=vitals['pvo2'],
        pvco2=vitals['pvco2'],
        # Respiratory
        respiration_rate=vitals['respiration_rate'],
        tidal_volume=vitals['tidal_volume'],
        fio2=vitals['fio2'],
        # Blood chemistry
        blood_ph=vitals['blood_ph'],
        # Cardiovascular - Core
        heart_rate=vitals['heart_rate'],
        map=vitals['map'],
        cardiac_output=vitals['cardiac_output'],
        # Cardiovascular - Extended
        cardiac_index=vitals.get('cardiac_index', 0.0),
        cvp=vitals.get('cvp', 0.0),
        pcwp=vitals.get('pcwp', 0.0),
        pulse_pressure=vitals.get('pulse_pressure', 0.0),
        stroke_volume=vitals.get('stroke_volume', 0.0),
        ejection_fraction=vitals.get('ejection_fraction', 0.0),
        systolic_bp=vitals.get('systolic_bp', 0.0),
        diastolic_bp=vitals.get('diastolic_bp', 0.0),
        # Derived metrics
        pf_ratio=vitals['pf_ratio'],
        # Shunt and oxygen delivery
        shunt_fraction=vitals.get('shunt_fraction', 0.0),
        svo2=vitals.get('svo2', 0.0),
        cao2=vitals.get('cao2', 0.0),
        cvo2=vitals.get('cvo2', 0.0),
        av_o2_diff=vitals.get('av_o2_diff', 0.0),
        hemoglobin=vitals.get('hemoglobin', 12.0),
        hematocrit=vitals.get('hematocrit', 36.0),
        # Biochemical markers
        lactate=vitals.get('lactate', 0.0),
        creatinine=vitals.get('creatinine', 0.0),
        # Stability flags
        respiratory_stable=respiratory_stable,
        hemodynamic_stable=is_hemodynamic_stable(vitals),
        # Protocol phase tracking
        sweep_gas_level=vitals.get('sweep_gas_level', 1.0),
        fdo2=vitals.get('fdo2', 1.0),
        protocol_step=protocol_step,
        ven_o2_conc=vitals.get('ven_o2_conc', 0.0),
        ven_co2_conc=vitals.get('ven_co2_conc', 0.0),
        art_o2_conc=vitals.get('art_o2_conc', 0.0),
        art_co2_conc=vitals.get('art_co2_conc', 0.0),
        rx_po2=vitals.get('rx_po2', 0.0),
        rx_pco2=vitals.get('rx_pco2', 0.0),
    )


def determine_weaning_outcome(
    profile: PatientProfile,
    post_ecmo_vitals: dict,
    during_ecmo_data: List[PhaseData]
) -> Tuple[bool, Optional[str]]:
    """
    Determine VV-ECMO weaning success/failure based on comprehensive criteria.

    Based on clinical weaning criteria from literature:
    - Respiratory: SpO2, PaO2, PaCO2, pH, RR, P/F ratio
    - Hemodynamic: MAP, Cardiac Index, CVP, PCWP, Pulse Pressure
    - Biochemical: Lactate, Creatinine trending
    - Stability during trial: No desaturation, hemodynamic stability
    """

    # === RESPIRATORY CRITERIA (Primary for VV-ECMO) ===
    # Oxygenation targets
    spo2_ok = post_ecmo_vitals['spo2'] >= 88  # Clinical target ≥88%
    pao2_ok = post_ecmo_vitals['pao2'] >= 55  # Clinical target ≥55 mmHg
    pf_ok = post_ecmo_vitals['pf_ratio'] >= 180  # P/F ratio threshold (180 is standard for ECMO weaning)

    # Ventilation targets
    paco2_ok = post_ecmo_vitals['paco2'] <= 55  # Permissive hypercapnia up to 55 mmHg
    ph_ok = post_ecmo_vitals['blood_ph'] >= 7.25  # Minimum acceptable pH
    rr_ok = post_ecmo_vitals['respiration_rate'] <= 35  # Tachypnea threshold

    # === HEMODYNAMIC CRITERIA ===
    # MAP: Mean Arterial Pressure (target ≥65 mmHg for adequate perfusion)
    map_ok = post_ecmo_vitals['map'] >= 65

    # Cardiac Index: target >2.1-2.2 L/min/m² (adequate cardiac output indexed to BSA)
    ci_ok = post_ecmo_vitals['cardiac_index'] >= 2.1

    # CVP: Central Venous Pressure (target 8-12 mmHg, avoid extremes)
    # Relaxed to 3-15 mmHg based on Pulse's physiological outputs
    cvp_ok = 3 <= post_ecmo_vitals['cvp'] <= 15

    # PCWP: Pulmonary Capillary Wedge Pressure (target <18 mmHg, avoid pulmonary edema)
    pcwp_ok = post_ecmo_vitals['pcwp'] < 18

    # Pulse Pressure: SBP - DBP (target >10-15 mmHg, indicates adequate stroke volume)
    pulse_pressure_ok = post_ecmo_vitals['pulse_pressure'] >= 10

    # Heart Rate: target 50-120 bpm (avoid extreme tachy/bradycardia)
    # Relaxed to 50-180 bpm due to Pulse Engine artifact where tachycardia (~177 bpm)
    # gets locked in during ARDS and doesn't resolve. 180 bpm threshold effectively
    # ignores this artifact while still catching true pathological tachycardia.
    hr_ok = 50 <= post_ecmo_vitals['heart_rate'] <= 180

    # === BIOCHEMICAL MARKERS ===
    # Lactate: target <2 mmol/L (tissue perfusion marker)
    lactate_ok = post_ecmo_vitals['lactate'] < 2.5  # Slightly relaxed for tolerance

    # Creatinine: should be stable or improving (check trending during weaning)
    baseline_creatinine = during_ecmo_data[0].creatinine if during_ecmo_data else 1.0
    creatinine_stable = post_ecmo_vitals['creatinine'] <= baseline_creatinine * 1.3  # Allow 30% increase

    # === STABILITY DURING WEANING TRIAL ===
    # Check for pulse pressure trend across protocol (should not have sustained decrease)
    pulse_pressure_trending_up = True
    if len(during_ecmo_data) >= 4:
        # Count significant drops - allow some variation, but not consistent decline
        significant_drops = 0
        for i in range(1, len(during_ecmo_data)):
            pp_change = during_ecmo_data[i].pulse_pressure - during_ecmo_data[i-1].pulse_pressure
            if pp_change < -8:  # Significant drop is concerning
                significant_drops += 1
        # Allow up to 3 minor drops across the protocol (which now has ~19 steps)
        if significant_drops > 3:
            pulse_pressure_trending_up = False

    # Check for desaturation during trial - only check consecutive drops > 7%
    # (Protocol has many steps, allow some variation)
    desaturation = False
    max_spo2_drop = 0
    for i in range(1, len(during_ecmo_data)):
        spo2_drop = during_ecmo_data[i-1].spo2 - during_ecmo_data[i].spo2
        max_spo2_drop = max(max_spo2_drop, spo2_drop)
        if spo2_drop > 7:  # Relaxed from 5% to 7%
            desaturation = True

    # Check hemodynamic stability during weaning (MAP only, not HR)
    # NOTE: HR is excluded from weaning stability checks due to a known Pulse Engine
    # artifact where tachycardia (~177 bpm) gets "locked in" and doesn't resolve even
    # as ARDS improves. HR is only evaluated at the post-ECMO timepoint where it has
    # clinical meaning. MAP instability during weaning is still checked as it indicates
    # true hemodynamic compromise.
    unstable_during_trial = False
    instability_reason = None
    for step in during_ecmo_data:
        # Only check stability at reduced flows (weaning territory)
        if step.ecmo_flow > 3.0:
            continue
        # Only check MAP during weaning - HR excluded due to Pulse artifact
        if step.map < 60:
            unstable_during_trial = True
            instability_reason = f"Hypotension during weaning (MAP {step.map:.1f} < 60 mmHg at {step.ecmo_flow}L)"
            break

    # === FAILURE CONDITIONS (prioritized by clinical severity) ===

    # Critical respiratory failures
    if not spo2_ok:
        return False, f"Hypoxemia (SpO2 {post_ecmo_vitals['spo2']:.1f}% < 88%)"
    if not pao2_ok:
        return False, f"Hypoxemia (PaO2 {post_ecmo_vitals['pao2']:.1f} < 55 mmHg)"
    if not ph_ok:
        return False, f"Severe acidosis (pH {post_ecmo_vitals['blood_ph']:.2f} < 7.25)"

    # Secondary respiratory criteria
    if not pf_ok:
        return False, f"Poor lung function (P/F ratio {post_ecmo_vitals['pf_ratio']:.1f} < 180)"
    if not paco2_ok:
        return False, f"Hypercapnia (PaCO2 {post_ecmo_vitals['paco2']:.1f} > 55 mmHg)"
    if not rr_ok:
        return False, f"Severe tachypnea (RR {post_ecmo_vitals['respiration_rate']:.1f} > 35/min)"

    # Hemodynamic failures
    if not map_ok:
        return False, f"Hypotension (MAP {post_ecmo_vitals['map']:.1f} < 65 mmHg)"
    if not hr_ok:
        return False, f"Abnormal heart rate (HR {post_ecmo_vitals['heart_rate']:.1f} outside 50-180 bpm)"
    if not ci_ok:
        return False, f"Low cardiac index (CI {post_ecmo_vitals['cardiac_index']:.2f} < 2.1 L/min/m²)"
    if not pcwp_ok:
        return False, f"Elevated PCWP (PCWP {post_ecmo_vitals['pcwp']:.1f} ≥ 18 mmHg) - risk of pulmonary edema"
    if not pulse_pressure_ok:
        return False, f"Low pulse pressure (PP {post_ecmo_vitals['pulse_pressure']:.1f} < 10 mmHg) - reduced stroke volume"
    if not cvp_ok:
        return False, f"Abnormal CVP (CVP {post_ecmo_vitals['cvp']:.1f} outside 6-15 mmHg)"

    # Biochemical failures
    if not lactate_ok:
        return False, f"Elevated lactate (Lactate {post_ecmo_vitals['lactate']:.1f} ≥ 2.5 mmol/L) - poor tissue perfusion"
    if not creatinine_stable:
        return False, f"Worsening renal function (Creatinine {post_ecmo_vitals['creatinine']:.2f} mg/dL, >30% increase)"

    # Instability during weaning trial
    if desaturation:
        return False, f"Desaturation during weaning (SpO2 drop {max_spo2_drop:.1f}% > 5%)"
    if unstable_during_trial:
        return False, instability_reason
    if not pulse_pressure_trending_up:
        return False, "Pulse pressure decreasing during weaning (concerning for cardiac decompensation)"

    # SUCCESS: All criteria met
    return True, None


def check_blood_flow_tolerance(vitals: dict) -> Tuple[bool, Optional[str]]:
    """Check if patient tolerates blood flow reduction.

    NOTE: HR and RR checks removed due to Pulse Engine artifacts where ARDS causes
    persistent tachycardia (~177 bpm) and tachypnea (40-80/min) that don't resolve.
    Focus on oxygenation (SpO2) and perfusion (MAP) as primary indicators.
    """
    if vitals['spo2'] < 85:  # Critical hypoxemia
        return False, f"SpO2 dropped to {vitals['spo2']:.1f}% (< 85%)"
    if vitals['map'] < 60:  # Critical hypotension
        return False, f"MAP dropped to {vitals['map']:.1f} mmHg (< 60)"
    # HR and RR checks removed - Pulse artifacts make these unreliable
    return True, None


def check_sweep_gas_tolerance(vitals: dict) -> Tuple[bool, Optional[str]]:
    """Check if patient tolerates sweep gas reduction (CO2 clearance).

    NOTE: PaCO2 threshold set to 65 mmHg to allow for Pulse's CO2 dynamics
    and permissive hypercapnia strategies. Focus on pH as safety limit.
    """
    if vitals['paco2'] >= 65:  # Permissive hypercapnia - pH is better indicator
        return False, f"CO2 accumulation: PaCO2 {vitals['paco2']:.1f} mmHg (≥ 65)"
    if vitals['blood_ph'] <= 7.20:  # Critical acidosis
        return False, f"Acidosis: pH {vitals['blood_ph']:.2f} (≤ 7.20)"
    return True, None


def check_fdo2_tolerance(vitals: dict) -> Tuple[bool, Optional[str]]:
    """Check if patient tolerates FdO2 reduction."""
    if vitals['spo2'] < 88:
        return False, f"Hypoxemia: SpO2 {vitals['spo2']:.1f}% (< 88%)"
    if vitals['pao2'] < 60:
        return False, f"Hypoxemia: PaO2 {vitals['pao2']:.1f} mmHg (< 60)"
    return True, None


def check_trial_tolerance(vitals: dict, pf_ratio: float) -> Tuple[bool, Optional[str]]:
    """Check if patient tolerates trial off ECMO.

    NOTE: Thresholds relaxed to account for Pulse Engine artifacts.
    Focus on critical safety limits rather than optimal clinical values.
    """
    if pf_ratio < 120:  # Relaxed from 150 - still indicates recovering lungs
        return False, f"Poor lung function: P/F ratio {pf_ratio:.1f} (< 120)"
    if vitals['paco2'] >= 65:  # Permissive hypercapnia
        return False, f"CO2 retention: PaCO2 {vitals['paco2']:.1f} mmHg (≥ 65)"
    if vitals['blood_ph'] <= 7.20:  # Critical acidosis
        return False, f"Acidosis: pH {vitals['blood_ph']:.2f} (≤ 7.20)"
    if vitals['spo2'] < 85:  # Critical hypoxemia
        return False, f"Hypoxemia: SpO2 {vitals['spo2']:.1f}% (< 85%)"
    # RR check removed - Pulse artifact
    if vitals['map'] < 60:  # Critical hypotension
        return False, f"Hypotension: MAP {vitals['map']:.1f} mmHg (< 60)"
    return True, None


def assess_readiness_for_weaning(vitals: dict, ventilator: VentilatorSettings) -> Tuple[bool, Optional[str]]:
    """
    Assess if patient is ready to begin weaning protocol.

    Readiness criteria:
    - P/F ratio ≥ 150-200
    - SpO2 ≥ 90%
    - FiO2 ≤ 50%
    - PEEP ≤ 10 cmH2O
    - Plateau pressure ≤ 30 cmH2O
    - MAP ≥ 65 mmHg
    - pH > 7.30
    """
    pf_ratio = vitals['pf_ratio']

    if pf_ratio < 150:
        return False, f"P/F ratio {pf_ratio:.1f} < 150"
    if vitals['spo2'] < 90:
        return False, f"SpO2 {vitals['spo2']:.1f}% < 90%"
    if ventilator.fio2 > 0.5:
        return False, f"FiO2 {ventilator.fio2*100:.0f}% > 50%"
    if ventilator.peep > 10:
        return False, f"PEEP {ventilator.peep:.0f} cmH2O > 10"
    if ventilator.plateau_pressure > 30:
        return False, f"Plateau pressure {ventilator.plateau_pressure:.0f} cmH2O > 30"
    if vitals['map'] < 65:
        return False, f"MAP {vitals['map']:.1f} mmHg < 65"
    if vitals['blood_ph'] <= 7.30:
        return False, f"pH {vitals['blood_ph']:.2f} ≤ 7.30"

    return True, None


def generate_single_example(
    patient_id: str,
    simulator: PulseSimulator,
    injury_mode: str = 'scheduled',
    entry_retire: dict = None,
    entry_severity_override: float = None,
    trial_checkpoints_min=None,
    ecmo_actuation: str = 'v1',
    protocol: str = 'v1',
    elso_params: dict = None,
) -> 'LabeledExample':
    """v2 entry point. injury_mode='scheduled' reproduces v1 exactly (same RNG stream).

    injury_mode:            'scheduled' (v1 per-step recovery) | 'frozen' (fixed at entry)
    entry_retire:           {'fast':f,'medium':f,'slow':f} fraction of initial injury retired by
                            trial entry (frozen mode only; default DEFAULT_ENTRY_RETIRE)
    entry_severity_override: fixed entry severity for both lungs (pilot severity grid)
    trial_checkpoints_min:  trial-off checkpoints in minutes; v1 default (3,6,10,15),
                            clinical (15,30,60,120)
    """
    assert injury_mode in ('scheduled', 'frozen'), injury_mode
    assert ecmo_actuation in ('v1', 'v2'), ecmo_actuation
    assert protocol in ('v1', 'elso'), protocol
    simulator.ecmo_actuation = ecmo_actuation
    meta = {}
    if protocol == 'elso':
        # The ELSO protocol is only defined on the corrected physics: injury fixed for the trial
        # and a working oxygenator. Running it on v1 physics would be meaningless.
        assert injury_mode == 'frozen' and ecmo_actuation == 'v2', \
            "protocol='elso' requires injury_mode='frozen' and ecmo_actuation='v2'"
        ex = _generate_single_example_elso(
            patient_id, simulator, entry_retire, entry_severity_override,
            tuple(trial_checkpoints_min) if trial_checkpoints_min else ELSO_DEFAULTS['off_sweep_checkpoints_min'],
            dict(ELSO_DEFAULTS, **(elso_params or {})), meta)
        ex.protocol = 'elso'
        ex.elso = meta['elso']
    else:
        ex = _generate_single_example_impl(
            patient_id, simulator, injury_mode, entry_retire, entry_severity_override,
            tuple(trial_checkpoints_min) if trial_checkpoints_min else (3, 6, 10, 15), meta)
    ex.injury_mode = injury_mode
    ex.entry_ards_severity_left, ex.entry_ards_severity_right = meta['entry']
    ex.trial_checkpoints_min = meta['trial_checkpoints_min']
    ex.ecmo_actuation = ecmo_actuation
    return ex


# =============================================================================
# ELSO VV-ECMO weaning protocol
# =============================================================================
# Primary source:
#   [ELSO] Tonna JE, Abrams D, Brodie D, et al. Management of Adult Patients Supported with
#          Venovenous Extracorporeal Membrane Oxygenation (VV ECMO): Guideline from the
#          Extracorporeal Life Support Organization (ELSO). ASAIO J 2021;67(6):601-610.
#          doi:10.1097/MAT.0000000000001432.  Table 7 = "Suggested approach to weaning from
#          VV ECMO via reduction of gas flow with preserved higher blood flows".
# Supporting sources:
#   [GRANT]  Grant AA, et al. A weaning protocol for venovenous ECMO with a review of the
#            literature. Artif Organs 2018;42(6):605-610. doi:10.1111/aor.13087.
#   [BROMAN] Broman LM, Malfertheiner MV, Montisci A, Pappalardo F. Weaning from veno-venous
#            ECMO: how I do it. J Thorac Dis 2018;10(Suppl 5):S692-S697. doi:10.21037/jtd.2017.09.95
#
# Every number below is either quoted from a source (tag in brackets) or marked
# MODELLING CHOICE with the reason. Nothing else is tunable without changing this table.
ELSO_DEFAULTS = {
    # --- blood flow ------------------------------------------------------------------
    # [ELSO T7] weaning is done "with preserved higher blood flows"; flow "maintained at
    # > 1 L/min per cannula". [GRANT] weaning proceeds at a flow of "3-4 L per minute".
    # MODELLING CHOICE: 4.0 L/min = upper end of Grant's range (ELSO: "higher" flows),
    # held constant for the whole protocol. The generator's two cannulae satisfy ELSO's
    # > 1 L/min per cannula.
    'blood_flow_L_min': 4.0,

    # --- FdO2 wean (ELSO Table 7, step 1) ---------------------------------------------
    # [ELSO T7] "Stepwise reduction in FDO2 from 1.0 to 0.21 in decrements of
    # approximately 20%". Read as absolute 0.2 decrements (the only reading that reaches
    # 0.21 in ~20% steps from 1.0): 1.0 -> 0.8 -> 0.6 -> 0.4 -> 0.21.
    'fdo2_steps': (0.8, 0.6, 0.4, 0.21),
    # [ELSO T7] "Maintain acceptable SpO2 > 92% or PaO2 of at least >= 70 mmHg".
    'fdo2_min_spo2_pct': 92.0,
    'fdo2_min_pao2_mmHg': 70.0,

    # --- sweep wean (ELSO Table 7, step 2) --------------------------------------------
    # [ELSO T7] "Stepwise reduction in sweep gas flow rate by 0.5 - 1 L/min to goal of
    # 1 L/min". [GRANT] decannulation candidacy at "sweep ... 1 L per minute".
    # MODELLING CHOICE: 1 L/min decrements (upper end of ELSO's 0.5-1).
    # MODELLING CHOICE: full support = 4 L/min of sweep. ELSO gives no starting sweep for
    # weaning, only that sweep "typically ranges from 1-9+ LPM" [ELSO]. 4 L/min is the
    # value at which ELSO's 1 L/min decrements to ELSO's 1 L/min goal reproduce this
    # generator's existing sweep fractions exactly (4/3/2/1/0 L/min = 100/75/50/25/0%),
    # so sweep columns stay comparable with the v1 dataset. Tunable (--sweep-full-L).
    'sweep_full_L_min': 4.0,
    'sweep_step_L_min': 1.0,
    'sweep_goal_L_min': 1.0,
    # Sweep (L/min) -> membrane CO2-clearance fraction used by the v2 oxygenator model.
    # MODELLING CHOICE: linear, fraction = sweep / sweep_full. [ELSO] states only that
    # "CO2 removal increases with increasing sweep gas flow"; the shape is not given.

    # --- "acceptable pH" and "excessive work of breathing" ----------------------------
    # [ELSO T7] requires "acceptable pH based on the patient's clinical condition without
    # excessive work of breathing" but gives no number for either.
    # pH: [ELSO Table 1] lists "Hypercapnic respiratory failure (pH < 7.25)" as an
    # INDICATION for VV ECMO (same threshold in [GRANT] Table 1). A patient below 7.25
    # off support therefore meets ELSO's own criterion for needing ECMO: fail if pH < 7.25.
    'min_ph': 7.25,
    # Work of breathing: [ELSO Table 5] weaning-readiness criterion "Respiratory rate
    # <= 28 bpm" (listed for intubated patients; ELSO gives no RR number for
    # non-intubated patients). Used as the work-of-breathing proxy: fail if RR > 28.
    'max_rr_bpm': 28.0,

    # --- off-sweep challenge (ELSO Table 7, step 3) and decannulation (step 4) --------
    # [ELSO T7] "trial off sweep gas for 2-3 hours or longer"; "Monitor SpO2"; "Check ABG
    # off sweep gas after allotted time". 2 h = ELSO's lower bound (also inside [BROMAN]:
    # Regensburg 30-60 min, Karolinska "hours" to overnight).
    # MODELLING CHOICE: monitoring checkpoints at 15/30/60/120 min (ELSO sets only the
    # total); the outcome is decided on the ABG "after allotted time" (the 120-min row).
    'off_sweep_checkpoints_min': (15, 30, 60, 120),
    # [ELSO T7 step 4] "Confirm off-sweep gas ABG demonstrates PaO2 >= 70 mmHg and
    # acceptable pH ... without excessive work of breathing".
    'decannulation_min_pao2_mmHg': 70.0,

    # --- readiness (ELSO Table 5, non-intubated column) -------------------------------
    # [ELSO Table 5] non-intubated: "PaO2 >= 70 mmHg on no more than a moderate amount of
    # supplemental O2" and "acceptable pH ... without excessive work of breathing".
    # The Pulse patient breathes spontaneously without a ventilator, so ELSO's
    # non-intubated column applies. Imaging criteria cannot be simulated and are omitted.
    'ready_min_pao2_mmHg': 70.0,
    # Supplemental O2. [ELSO Table 5] ("Oxygenation, ventilation and radiographic conditions
    # sufficient for initiating a weaning trial"), non-intubated: "PaO2 >= 70 mmHg on no more
    # than a moderate amount of supplemental O2 (example: <=6 LPM NC or facemask, or <=40LPM
    # with FiO2 <=0.3 on high flow nasal cannula)". v2.2: FiO2 0.30, the FiO2 cap of ELSO's
    # high-flow example, delivered to the engine for the whole protocol, including the
    # off-sweep challenge (PulseSimulator.set_inspired_o2). MODELLING CHOICE (our reading):
    # Table 5 is a criterion for initiating a weaning trial, and ELSO Table 7 states no FiO2
    # for the off-sweep ABG, so room air and this allowance are both readings of ELSO. This is
    # also the FiO2 used for P/F bookkeeping, so P/F columns are true PaO2/FiO2 (v1 divided by
    # FiO2 values never delivered).
    # Changed after the v2.1 room-air pilot (data/pilot_grid_v21.csv): on room air COPD
    # patients' off-sweep PaO2 plateaued at ~68-70 mmHg (label threshold 70), so the external
    # 79% rate could be met only by collapsing entry injury to near the 0.05 floor
    # (experiments/v2/evidence/calibration_pilot_grid_v21_stratified.json).
    # 0.21 reproduces v2.1 exactly (v2 additionally needs gasoff_refresh_s=None): room air is
    # Pulse's standard environment, so no action is issued and no settling time is added.
    'patient_fio2': 0.30,
    # MODELLING CHOICE: after switching the inspired gas, hold 10 min before the baseline
    # reading so it is taken at the new steady state, not during the O2 wash-in (the
    # baseline would otherwise be read 30-120 s after the switch). Only used when
    # patient_fio2 != 0.21.
    'fio2_settle_s': 600.0,

    # --- patient model ----------------------------------------------------------------
    # Build each Pulse patient from the profile (sex, age, weight, height) instead of the two
    # standard patient files, and model COPD / pulmonary fibrosis as Pulse conditions. See
    # PulseSimulator.patient_model for the severities used and their source.
    'patient_model': 'profile',
    'comorbidity_conditions': True,

    # --- simulation step length --------------------------------------------------------
    # MODELLING CHOICE (compute budget, not clinical): 5 min of physiology per step.
    # Clinically [ELSO] "weaning may occur over several hours to days" and [GRANT] runs
    # daily trials; this generator cannot simulate days per patient at cohort scale.
    'step_minutes': 5.0,

    # --- gas-off fidelity (v2.1) -------------------------------------------------------
    # With sweep off the oxygenator must return blood unchanged (outlet gas = inlet gas).
    # v2 matched the outlet to the venous gas ONCE, at switch-off; that venous blood was still
    # being oxygenated by the circuit at the last sweep step, so for the whole off-sweep
    # challenge the outlet sat ~7 mmHg above venous PO2 and raised off-sweep PaO2 by a median
    # 5.1 mmHg (8 replayed patients; experiments/v2/evidence/f2_gasoff_residual.*). v2.1
    # re-matches the outlet to the CURRENT venous gas every gasoff_refresh_s seconds while gas
    # is off (validated: outlet minus venous PO2 ~0.001 mmHg). None reproduces v2.
    # MODELLING CHOICE: 60 s (any interval of a few minutes or less removes the bias).
    'gasoff_refresh_s': 60.0,
}


def _elso_fdo2_tolerated(v, p):
    """[ELSO T7 step 1] maintain SpO2 > 92% OR PaO2 >= 70 mmHg."""
    if v['spo2'] > p['fdo2_min_spo2_pct'] or v['pao2'] >= p['fdo2_min_pao2_mmHg']:
        return True, None
    return False, (f"FdO2 wean: SpO2 {v['spo2']:.1f}% <= {p['fdo2_min_spo2_pct']:g}% and "
                   f"PaO2 {v['pao2']:.1f} < {p['fdo2_min_pao2_mmHg']:g} mmHg [ELSO T7]")


def _elso_ventilation_tolerated(v, p, where):
    """[ELSO T7 step 2] acceptable pH (< 7.25 = fail, ELSO T1) and work of breathing (RR > 28 = fail, ELSO T5)."""
    if v['blood_ph'] < p['min_ph']:
        return False, f"{where}: pH {v['blood_ph']:.2f} < {p['min_ph']} [ELSO T1/T7]"
    if v['respiration_rate'] > p['max_rr_bpm']:
        return False, f"{where}: RR {v['respiration_rate']:.1f} > {p['max_rr_bpm']:g} bpm [ELSO T5/T7]"
    return True, None


def _elso_decannulation_ok(v, p):
    """[ELSO T7 step 4] off-sweep PaO2 >= 70 mmHg, acceptable pH, no excessive work of breathing."""
    if v['pao2'] < p['decannulation_min_pao2_mmHg']:
        return False, f"Off-sweep PaO2 {v['pao2']:.1f} < {p['decannulation_min_pao2_mmHg']:g} mmHg [ELSO T7]"
    return _elso_ventilation_tolerated(v, p, 'Off-sweep')


def _generate_single_example_elso(patient_id, simulator, entry_retire, entry_severity_override,
                                  checkpoints, p, meta):
    """ELSO Table 7 weaning on the v2 physics (injury fixed for the trial, working oxygenator).

    Phases and the column keys they fill:
      readiness   full support: flow p.blood_flow, sweep full, FdO2 1.0     -> bf_4_0L_*
      step 1      FdO2 0.8 / 0.6 / 0.4 / 0.21 at full sweep                 -> fdo2_{80,60,40,21}pct_*
      step 2      sweep 3 / 2 / 1 L/min at FdO2 0.21                        -> sg_{75,50,25}pct_*
      step 3      sweep 0 (off-sweep challenge), checkpoints                -> sg_0pct_*, trial_{15..120}min_*
      label       ELSO step-4 criteria on the final off-sweep ABG
    protocol_phase_reached: 'not_ready' | 'fdo2' | 'sweep_gas' | 'trial_off' | 'completed'
    """
    if not PULSE_AVAILABLE:
        raise RuntimeError("protocol='elso' needs the Pulse engine; the synthetic fallback "
                           "does not model the v2 oxygenator")
    simulator.patient_model = p['patient_model']
    simulator.comorbidity_conditions = bool(p['comorbidity_conditions'])
    profile = generate_patient_profile(patient_id, pulse_valid=(p['patient_model'] == 'profile'))
    entry_left, entry_right = _entry_severity(profile, 'frozen', entry_retire, entry_severity_override)
    meta['entry'] = (entry_left, entry_right)
    meta['trial_checkpoints_min'] = tuple(checkpoints)
    meta['elso'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}

    step_s = p['step_minutes'] * 60
    flow = p['blood_flow_L_min']

    # Strict actuation: the PulseSimulator setters swallow exceptions and return False, and
    # advance_time ignores the engine's own return value (False = irreversible state). Here
    # every call must succeed, or the patient is raised as an ERROR (recorded by the driver
    # in *.errors.csv) instead of being written as if the manoeuvre had happened.
    def _must(ok, what):
        if ok is False or ok is None:
            raise RuntimeError(f"Pulse actuation failed: {what}")

    def _adv(seconds):
        _must(simulator.engine.advance_time_s(seconds), f"advance_time_s({seconds:.0f}s)")

    def _vit():
        vv = simulator.get_vitals(bsa=profile.bsa)
        if vv is None:
            raise RuntimeError("Pulse get_vitals returned None")
        bad = [k for k in ('spo2', 'pao2', 'paco2', 'blood_ph', 'respiration_rate', 'map', 'heart_rate')
               if not np.isfinite(vv.get(k, np.nan))]
        if bad:
            raise RuntimeError(f"non-finite vitals from Pulse: {bad}")
        return vv

    _must(simulator.initialize_patient(profile, entry_left, entry_right), "initialize_patient")
    simulator.ecmo_settings = ECMOProtocolSettings()
    simulator.ventilator = VentilatorSettings()
    simulator.fio2 = p['patient_fio2']          # bookkeeping == what the engine actually delivers
    if hasattr(simulator, 'ventilator') and simulator.ventilator is not None:
        simulator.ventilator.fio2 = p['patient_fio2']
    # v2.2: supplemental O2 for the whole protocol, then a settling period so the baseline is
    # at steady state. Room air (0.21) is Pulse's standard environment, so no action and no
    # settling time are added and v2.1 runs reproduce exactly.
    if abs(p['patient_fio2'] - 0.21) > 1e-9:
        _must(simulator.set_inspired_o2(p['patient_fio2']), f"set_inspired_o2({p['patient_fio2']})")
        _adv(p['fio2_settle_s'])
    # Read the delivered inspired O2 back from the engine: a dropped action must not pass silently.
    o2_rb = simulator.read_ambient_o2()
    if not np.isfinite(o2_rb) or abs(o2_rb - p['patient_fio2']) > 1e-6:
        raise RuntimeError(f"inspired O2 read-back {o2_rb} != patient_fio2 {p['patient_fio2']}")
    meta['elso']['ambient_o2_readback'] = o2_rb

    def _ex(phase_reached, success, reason, during, trial, post):
        return LabeledExample(patient=profile, pre_ecmo=pre_ecmo, during_ecmo_steps=during,
                              trial_off_steps=trial, post_ecmo=post, weaning_success=success,
                              failure_reason=reason, protocol_phase_reached=phase_reached)

    def _step(phase, vitals, ts, protocol_step, fl=flow):
        return create_phase_data(phase=phase, ecmo_flow=fl, timestamp_s=ts, vitals=vitals,
                                 respiratory_stable=is_respiratory_stable(vitals, phase),
                                 protocol_step=protocol_step)

    # ---- baseline (before ECMO) ----
    simulator.advance_until_stable(max_time_s=120, check_interval_s=10, threshold_pct=2.0, min_stable_checks=2)
    pre_ecmo = _step('pre_ecmo', _vit(), 0, 'baseline', fl=0)

    during, trial = [], []
    ts = 0

    # ---- full support at constant flow ----
    _must(simulator.attach_ecmo(flow), f"attach_ecmo({flow})")
    simulator.ecmo_settings.blood_flow = flow
    simulator.ecmo_settings.sweep_gas_level = 1.0
    simulator.ecmo_settings.fdo2 = 1.0
    _adv(step_s)
    ts += step_s
    v = _vit()
    during.append(_step('during_ecmo', v, ts, 'blood_flow'))
    # Readiness [ELSO T5, non-intubated]: PaO2 >= 70 and acceptable pH / work of breathing.
    ok = v['pao2'] >= p['ready_min_pao2_mmHg']
    reason = None if ok else f"Not ready: PaO2 {v['pao2']:.1f} < {p['ready_min_pao2_mmHg']:g} mmHg on full support [ELSO T5]"
    if ok:
        ok, reason = _elso_ventilation_tolerated(v, p, 'Not ready')
    if not ok:
        return _ex('not_ready', False, reason, during, [], during[-1])

    # ---- step 1: FdO2 wean at full sweep ----
    for f in p['fdo2_steps']:
        _must(simulator.set_fdo2(f), f"set_fdo2({f})")
        _adv(step_s)
        ts += step_s
        v = _vit()
        during.append(_step('during_ecmo', v, ts, 'fdo2'))
        ok, reason = _elso_fdo2_tolerated(v, p)
        if not ok:
            return _ex('fdo2', False, reason, during, [], during[-1])

    # ---- step 2: sweep wean (L/min) at FdO2 0.21 ----
    full = p['sweep_full_L_min']
    levels, s = [], full - p['sweep_step_L_min']
    while s >= p['sweep_goal_L_min'] - 1e-9:
        levels.append(round(s, 3))
        s -= p['sweep_step_L_min']
    for L in levels:
        _must(simulator.set_sweep_gas_level(L / full), f"set_sweep_gas_level({L}/{full})")
        _adv(step_s)
        ts += step_s
        v = _vit()
        during.append(_step('during_ecmo', v, ts, 'sweep_gas'))
        ok, reason = _elso_ventilation_tolerated(v, p, f'Sweep {L:g} L/min')
        if not ok:
            return _ex('sweep_gas', False, reason, during, [], during[-1])

    # ---- step 3: off-sweep challenge (sweep 0 = gas off, outlet = venous) ----
    refresh = p.get('gasoff_refresh_s')

    def _adv_gasoff(seconds):
        """Advance with gas off. v2.1: re-match the outlet to the current venous gas before every
        chunk of at most `refresh` seconds, so the circuit adds nothing (see ELSO_DEFAULTS)."""
        if not refresh:
            return _adv(seconds)                       # v2 behaviour: matched once at switch-off
        remaining = float(seconds)
        while remaining > 1e-9:
            dt = min(float(refresh), remaining)
            _must(simulator._prescribe_relative(0.0, simulator.ecmo_settings.fdo2, simulator.current_flow),
                  "gas-off outlet refresh")
            _adv(dt)
            remaining -= dt

    _must(simulator.set_sweep_gas_level(0.0), "set_sweep_gas_level(0)")
    _adv_gasoff(step_s)
    ts += step_s
    v = _vit()
    during.append(_step('during_ecmo', v, ts, 'sweep_gas'))      # -> sg_0pct_* (sweep just switched off)
    prev = 0
    for m in checkpoints:
        _adv_gasoff((m - prev) * 60)
        ts += (m - prev) * 60
        prev = m
        v = _vit()
        trial.append(_step('trial_off', v, ts, 'trial_off'))
        # [ELSO T7] "Monitor SpO2" during the challenge; ELSO gives no stop threshold, so the
        # challenge runs to the allotted time and is judged on the final ABG (step 4).

    # ---- step 4: decannulation criteria on the off-sweep ABG after the allotted time ----
    success, reason = _elso_decannulation_ok(v, p)
    # MODELLING CHOICE: decannulate and observe 10 min (as v1) so final_* columns exist.
    _must(simulator.detach_ecmo(), "detach_ecmo")
    _adv(600)
    post = _step('post_ecmo', _vit(), ts + 600, 'completed', fl=0)
    return _ex('completed', success, reason, during, trial, post)


def _generate_single_example_impl(
    patient_id: str,
    simulator: PulseSimulator,
    injury_mode, entry_retire, entry_severity_override, trial_checkpoints_min, meta,
) -> LabeledExample:
    """
    Generate a single labeled training example following the complete VV-ECMO weaning protocol.

    Protocol phases:
    1. Assessment of readiness
    2. Blood flow reduction (5.0 → 4.5 → 4.0 → ... → 2.0 L/min, 0.5 L/min steps)
    3. Sweep gas reduction (100% → 75% → 50% → 25% → 0%, simulated via O2/CO2)
    4. FdO2 reduction (1.0 → 0.9 → ... → 0.21)
    5. Trial off (2 hours with monitoring at 15, 30, 60, 120 min)
    6. Removal assessment

    Each step includes 30-minute stabilization period.
    """

    profile = generate_patient_profile(patient_id)

    # v2: lung injury at trial entry (== initial severities in scheduled/v1 mode)
    entry_left, entry_right = _entry_severity(profile, injury_mode, entry_retire, entry_severity_override)
    meta['entry'] = (entry_left, entry_right)
    meta['trial_checkpoints_min'] = tuple(trial_checkpoints_min)

    # Initialize with ARDS
    if PULSE_AVAILABLE:
        simulator.initialize_patient(profile, entry_left, entry_right)
        simulator.ecmo_settings = ECMOProtocolSettings()
        simulator.ventilator = VentilatorSettings()

    current_ards = (entry_left + entry_right) / 2
    current_ards_left = entry_left
    current_ards_right = entry_right

    # === PHASE 1: Pre-ECMO (Baseline) ===
    if PULSE_AVAILABLE:
        simulator.fio2 = 0.9
        _stabilized, _elapsed = simulator.advance_until_stable(
            max_time_s=120, check_interval_s=10, threshold_pct=2.0, min_stable_checks=2
        )
        vitals = simulator.get_vitals(bsa=profile.bsa)
    else:
        vitals = simulate_vitals_synthetic(profile, 'pre_ecmo', 0, current_ards, 0.0, 0.0)

    pre_ecmo = create_phase_data(
        phase='pre_ecmo',
        ecmo_flow=0,
        timestamp_s=0,
        vitals=vitals,
        respiratory_stable=False,
        protocol_step='baseline'
    )

    during_ecmo_steps = []
    trial_off_steps = []
    timestamp = 0
    failure_reason = None
    protocol_phase_reached = 'blood_flow'
    weaning_success = False

    # Calculate recovery per step - total steps across all phases
    # Blood flow: 7 steps (5.0 → 2.0), Sweep gas: 4 steps, FdO2: ~8 steps, Trial: 1
    total_protocol_steps = 20
    recovery_per_step = calculate_recovery_per_step(profile, total_protocol_steps)
    step_count = 0

    def _severity_at(sc):
        """Lung injury at protocol step sc. Frozen mode: constant at trial entry."""
        if injury_mode == 'frozen':
            return entry_left, entry_right
        return (max(0.05, profile.initial_ards_severity_left  - recovery_per_step * sc),
                max(0.05, profile.initial_ards_severity_right - recovery_per_step * sc))

    # === Initialize ECMO at high settings ===
    if PULSE_AVAILABLE:
        simulator.fio2 = 0.5
        simulator.ventilator.fio2 = 0.5
        simulator.attach_ecmo(5.0)
        simulator.ecmo_settings.blood_flow = 5.0
        simulator.ecmo_settings.sweep_gas_level = 1.0
        simulator.ecmo_settings.fdo2 = 1.0
        simulator.advance_time(300)  # Initial stabilization on ECMO
    else:
        sweep_gas_level = 1.0
        fdo2_level = 1.0

    timestamp = 300

    # === PHASE 2: BLOOD FLOW REDUCTION ===
    # 5.0 → 4.5 → 4.0 → 3.5 → 3.0 → 2.5 → 2.0 L/min (0.5 L/min steps)
    flow_levels = [5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0]

    for i, flow in enumerate(flow_levels):
        # Gradual lung recovery during ECMO support
        if step_count > 0:
            new_ards_left, new_ards_right = _severity_at(step_count)
            if PULSE_AVAILABLE and injury_mode != 'frozen':
                simulator.update_ards_severity(new_ards_left, new_ards_right)
            current_ards_left = new_ards_left
            current_ards_right = new_ards_right
            current_ards = (new_ards_left + new_ards_right) / 2

        if PULSE_AVAILABLE:
            simulator.set_ecmo_flow(flow)
            # 5-minute stabilization period (reduced from 30 min for faster generation)
            simulator.advance_time(5 * 60)
            vitals = simulator.get_vitals(bsa=profile.bsa)
        else:
            vitals = simulate_vitals_synthetic(
                profile, 'during_ecmo', flow, current_ards,
                sweep_gas_level=1.0, fdo2=1.0
            )

        step = create_phase_data(
            phase='during_ecmo',
            ecmo_flow=flow,
            timestamp_s=timestamp,
            vitals=vitals,
            respiratory_stable=is_respiratory_stable(vitals, 'during_ecmo'),
            protocol_step='blood_flow'
        )
        during_ecmo_steps.append(step)
        timestamp += 5 * 60  # Match reduced stabilization time
        step_count += 1

        # Check tolerance (except for first step which is baseline on ECMO)
        if i > 0:
            tolerating, reason = check_blood_flow_tolerance(vitals)
            if not tolerating:
                failure_reason = f"Blood flow reduction failed at {flow} L/min: {reason}"
                protocol_phase_reached = 'blood_flow'
                # Return early with failure
                return LabeledExample(
                    patient=profile,
                    pre_ecmo=pre_ecmo,
                    during_ecmo_steps=during_ecmo_steps,
                    trial_off_steps=[],
                    post_ecmo=create_phase_data(
                        phase='post_ecmo', ecmo_flow=flow, timestamp_s=timestamp,
                        vitals=vitals, respiratory_stable=False, protocol_step='failed'
                    ),
                    weaning_success=False,
                    failure_reason=failure_reason,
                    protocol_phase_reached=protocol_phase_reached,
                )

    # === PHASE 3: SWEEP GAS REDUCTION ===
    # 100% → 75% → 50% → 25% → 0% (simulated via O2/CO2 concentrations)
    sweep_levels = [0.75, 0.50, 0.25, 0.0]
    protocol_phase_reached = 'sweep_gas'

    for sweep_level in sweep_levels:
        # Continue lung recovery
        step_count += 1
        new_ards_left, new_ards_right = _severity_at(step_count)
        if PULSE_AVAILABLE and injury_mode != 'frozen':
            simulator.update_ards_severity(new_ards_left, new_ards_right)
        current_ards_left = new_ards_left
        current_ards_right = new_ards_right
        current_ards = (new_ards_left + new_ards_right) / 2

        if PULSE_AVAILABLE:
            simulator.set_sweep_gas_level(sweep_level)
            # 5-minute stabilization period (reduced from 30 min for faster generation)
            simulator.advance_time(5 * 60)
            vitals = simulator.get_vitals(bsa=profile.bsa)
        else:
            sweep_gas_level = sweep_level
            vitals = simulate_vitals_synthetic(
                profile, 'during_ecmo', 2.0, current_ards,
                sweep_gas_level=sweep_level, fdo2=1.0
            )

        step = create_phase_data(
            phase='during_ecmo',
            ecmo_flow=2.0,  # Blood flow at minimum during sweep gas reduction
            timestamp_s=timestamp,
            vitals=vitals,
            respiratory_stable=is_respiratory_stable(vitals, 'during_ecmo'),
            protocol_step='sweep_gas'
        )
        during_ecmo_steps.append(step)
        timestamp += 5 * 60  # Match reduced stabilization time

        # Check CO2 clearance tolerance
        tolerating, reason = check_sweep_gas_tolerance(vitals)
        if not tolerating:
            failure_reason = f"Sweep gas reduction failed at {sweep_level*100:.0f}%: {reason}"
            protocol_phase_reached = 'sweep_gas'
            return LabeledExample(
                patient=profile,
                pre_ecmo=pre_ecmo,
                during_ecmo_steps=during_ecmo_steps,
                trial_off_steps=[],
                post_ecmo=create_phase_data(
                    phase='post_ecmo', ecmo_flow=2.0, timestamp_s=timestamp,
                    vitals=vitals, respiratory_stable=False, protocol_step='failed'
                ),
                weaning_success=False,
                failure_reason=failure_reason,
                protocol_phase_reached=protocol_phase_reached,
            )

    # === PHASE 4: FdO2 REDUCTION ===
    # 1.0 → 0.9 → ... → 0.21 (room air)
    fdo2_levels = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.21]
    protocol_phase_reached = 'fdo2'

    for fdo2_val in fdo2_levels:
        # Continue lung recovery
        step_count += 1
        new_ards_left, new_ards_right = _severity_at(step_count)
        if PULSE_AVAILABLE and injury_mode != 'frozen':
            simulator.update_ards_severity(new_ards_left, new_ards_right)
        current_ards_left = new_ards_left
        current_ards_right = new_ards_right
        current_ards = (new_ards_left + new_ards_right) / 2

        if PULSE_AVAILABLE:
            simulator.set_fdo2(fdo2_val)
            # 5-minute stabilization period (reduced from 30 min for faster generation)
            simulator.advance_time(5 * 60)
            vitals = simulator.get_vitals(bsa=profile.bsa)
        else:
            fdo2_level = fdo2_val
            vitals = simulate_vitals_synthetic(
                profile, 'during_ecmo', 2.0, current_ards,
                sweep_gas_level=0.0, fdo2=fdo2_val
            )

        step = create_phase_data(
            phase='during_ecmo',
            ecmo_flow=2.0,
            timestamp_s=timestamp,
            vitals=vitals,
            respiratory_stable=is_respiratory_stable(vitals, 'during_ecmo'),
            protocol_step='fdo2'
        )
        during_ecmo_steps.append(step)
        timestamp += 5 * 60  # Match reduced stabilization time

        # Check oxygenation tolerance
        tolerating, reason = check_fdo2_tolerance(vitals)
        if not tolerating:
            failure_reason = f"FdO2 reduction failed at {fdo2_val*100:.0f}%: {reason}"
            protocol_phase_reached = 'fdo2'
            return LabeledExample(
                patient=profile,
                pre_ecmo=pre_ecmo,
                during_ecmo_steps=during_ecmo_steps,
                trial_off_steps=[],
                post_ecmo=create_phase_data(
                    phase='post_ecmo', ecmo_flow=2.0, timestamp_s=timestamp,
                    vitals=vitals, respiratory_stable=False, protocol_step='failed'
                ),
                weaning_success=False,
                failure_reason=failure_reason,
                protocol_phase_reached=protocol_phase_reached,
            )

    # === PHASE 5: TRIAL OFF ECMO ===
    # Blood flow at minimum (2 L/min), sweep gas OFF
    # Monitor at 3, 6, 10, 15 minutes (reduced from 15, 30, 60, 120 for faster generation)
    trial_checkpoints = list(trial_checkpoints_min)
    protocol_phase_reached = 'trial_off'

    if PULSE_AVAILABLE:
        simulator.configure_trial_off()

    previous_time = 0
    for checkpoint in trial_checkpoints:
        duration_min = checkpoint - previous_time
        previous_time = checkpoint

        # Continue lung recovery during trial
        step_count += 0.5  # Slower recovery counting during trial
        new_ards_left, new_ards_right = _severity_at(step_count)
        if PULSE_AVAILABLE and injury_mode != 'frozen':
            simulator.update_ards_severity(new_ards_left, new_ards_right)
        current_ards_left = new_ards_left
        current_ards_right = new_ards_right
        current_ards = (new_ards_left + new_ards_right) / 2

        if PULSE_AVAILABLE:
            simulator.advance_time(duration_min * 60)
            vitals = simulator.get_vitals(bsa=profile.bsa)
        else:
            vitals = simulate_vitals_synthetic(
                profile, 'trial_off', 2.0, current_ards,
                sweep_gas_level=0.0, fdo2=0.21
            )

        pf_ratio = vitals['pao2'] / simulator.fio2 if PULSE_AVAILABLE else vitals['pf_ratio']

        step = create_phase_data(
            phase='trial_off',
            ecmo_flow=2.0,  # Minimum flow to prevent thrombosis
            timestamp_s=timestamp,
            vitals=vitals,
            respiratory_stable=is_respiratory_stable(vitals, 'post_ecmo'),
            protocol_step='trial_off'
        )
        trial_off_steps.append(step)
        timestamp += duration_min * 60

        # Check trial tolerance
        tolerating, reason = check_trial_tolerance(vitals, pf_ratio)
        if not tolerating:
            failure_reason = f"Trial off failed at {checkpoint} min: {reason}"
            protocol_phase_reached = 'trial_off'
            return LabeledExample(
                patient=profile,
                pre_ecmo=pre_ecmo,
                during_ecmo_steps=during_ecmo_steps,
                trial_off_steps=trial_off_steps,
                post_ecmo=create_phase_data(
                    phase='post_ecmo', ecmo_flow=2.0, timestamp_s=timestamp,
                    vitals=vitals, respiratory_stable=False, protocol_step='failed'
                ),
                weaning_success=False,
                failure_reason=failure_reason,
                protocol_phase_reached=protocol_phase_reached,
            )

    # === PHASE 6: POST-ECMO (DECANNULATION) ===
    # Final assessment after successful 2-hour trial
    protocol_phase_reached = 'completed'

    # Final recovery state
    final_ards_left, final_ards_right = _severity_at(step_count)
    final_ards = (final_ards_left + final_ards_right) / 2

    if PULSE_AVAILABLE:
        if injury_mode != 'frozen':
            simulator.update_ards_severity(final_ards_left, final_ards_right)
        simulator.fio2 = 0.4
        simulator.detach_ecmo()
        simulator.advance_time(600)  # 10 min post-decannulation observation
        vitals = simulator.get_vitals(bsa=profile.bsa)
    else:
        vitals = simulate_vitals_synthetic(profile, 'post_ecmo', 0, final_ards, 0.0, 0.0)

    post_ecmo = create_phase_data(
        phase='post_ecmo',
        ecmo_flow=0,
        timestamp_s=timestamp + 600,
        vitals=vitals,
        respiratory_stable=is_respiratory_stable(vitals, 'post_ecmo'),
        protocol_step='completed'
    )

    # Final outcome determination using comprehensive criteria
    weaning_success, failure_reason = determine_weaning_outcome(
        profile, vitals, during_ecmo_steps + trial_off_steps
    )

    return LabeledExample(
        patient=profile,
        pre_ecmo=pre_ecmo,
        during_ecmo_steps=during_ecmo_steps,
        trial_off_steps=trial_off_steps,
        post_ecmo=post_ecmo,
        weaning_success=weaning_success,
        failure_reason=failure_reason,
        protocol_phase_reached=protocol_phase_reached,
    )


def _init_step_features(row: dict, prefix: str) -> None:
    """Initialize all features for a protocol step with NaN values."""
    # Respiratory
    row[f'{prefix}_spo2'] = np.nan
    row[f'{prefix}_pao2'] = np.nan
    row[f'{prefix}_paco2'] = np.nan
    row[f'{prefix}_pvo2'] = np.nan
    row[f'{prefix}_pf_ratio'] = np.nan
    row[f'{prefix}_rr'] = np.nan
    row[f'{prefix}_ph'] = np.nan
    # Core cardiovascular
    row[f'{prefix}_hr'] = np.nan
    row[f'{prefix}_map'] = np.nan
    row[f'{prefix}_cardiac_output'] = np.nan
    # Extended hemodynamic
    row[f'{prefix}_cardiac_index'] = np.nan
    row[f'{prefix}_cvp'] = np.nan
    row[f'{prefix}_pcwp'] = np.nan
    row[f'{prefix}_pulse_pressure'] = np.nan
    row[f'{prefix}_stroke_volume'] = np.nan
    row[f'{prefix}_ejection_fraction'] = np.nan
    # Biochemical markers
    row[f'{prefix}_lactate'] = np.nan
    row[f'{prefix}_creatinine'] = np.nan
    # ARDS state
    row[f'{prefix}_ards_severity'] = np.nan
    # Stability
    row[f'{prefix}_resp_stable'] = np.nan
    row[f'{prefix}_hemo_stable'] = np.nan
    # Shunt and oxygen delivery
    row[f'{prefix}_shunt_fraction'] = np.nan
    row[f'{prefix}_svo2'] = np.nan
    row[f'{prefix}_cao2'] = np.nan
    row[f'{prefix}_av_o2_diff'] = np.nan
    # Delta features
    row[f'{prefix}_spo2_delta'] = np.nan
    row[f'{prefix}_pao2_delta'] = np.nan
    row[f'{prefix}_shunt_delta'] = np.nan
    row[f'{prefix}_pp_delta'] = np.nan
    row[f'{prefix}_lactate_delta'] = np.nan
    # v2 gas-content anchors
    row[f'{prefix}_ven_o2_conc'] = np.nan
    row[f'{prefix}_ven_co2_conc'] = np.nan
    row[f'{prefix}_art_o2_conc'] = np.nan
    row[f'{prefix}_art_co2_conc'] = np.nan
    row[f'{prefix}_rx_po2'] = np.nan
    row[f'{prefix}_rx_pco2'] = np.nan


def _add_step_features(
    row: dict,
    prefix: str,
    step: PhaseData,
    prev_spo2: float,
    prev_pao2: float,
    prev_shunt: float,
    prev_pp: float,
    prev_lactate: float
) -> None:
    """Add features for a single protocol step to the row dictionary."""
    # Respiratory
    row[f'{prefix}_spo2'] = step.spo2
    row[f'{prefix}_pao2'] = step.pao2
    row[f'{prefix}_paco2'] = step.paco2
    row[f'{prefix}_pvo2'] = step.pvo2
    row[f'{prefix}_pf_ratio'] = step.pf_ratio
    row[f'{prefix}_rr'] = step.respiration_rate
    row[f'{prefix}_ph'] = step.blood_ph
    # Core cardiovascular
    row[f'{prefix}_hr'] = step.heart_rate
    row[f'{prefix}_map'] = step.map
    row[f'{prefix}_cardiac_output'] = step.cardiac_output
    # Extended hemodynamic (from weaning criteria)
    row[f'{prefix}_cardiac_index'] = step.cardiac_index
    row[f'{prefix}_cvp'] = step.cvp
    row[f'{prefix}_pcwp'] = step.pcwp
    row[f'{prefix}_pulse_pressure'] = step.pulse_pressure
    row[f'{prefix}_stroke_volume'] = step.stroke_volume
    row[f'{prefix}_ejection_fraction'] = step.ejection_fraction
    # Biochemical markers
    row[f'{prefix}_lactate'] = step.lactate
    row[f'{prefix}_creatinine'] = step.creatinine
    # ARDS state
    row[f'{prefix}_ards_severity'] = step.current_ards_severity
    # Stability
    row[f'{prefix}_resp_stable'] = 1 if step.respiratory_stable else 0
    row[f'{prefix}_hemo_stable'] = 1 if step.hemodynamic_stable else 0
    # Shunt and oxygen delivery
    row[f'{prefix}_shunt_fraction'] = step.shunt_fraction
    row[f'{prefix}_svo2'] = step.svo2
    row[f'{prefix}_cao2'] = step.cao2
    row[f'{prefix}_av_o2_diff'] = step.av_o2_diff

    # Rate of change features (delta per step) - KEY PREDICTORS
    row[f'{prefix}_spo2_delta'] = step.spo2 - prev_spo2
    row[f'{prefix}_pao2_delta'] = step.pao2 - prev_pao2
    row[f'{prefix}_shunt_delta'] = step.shunt_fraction - prev_shunt
    row[f'{prefix}_pp_delta'] = step.pulse_pressure - prev_pp  # Should increase = good sign
    row[f'{prefix}_lactate_delta'] = step.lactate - prev_lactate  # Should decrease = good
    # v2 gas-content anchors
    row[f'{prefix}_ven_o2_conc'] = step.ven_o2_conc
    row[f'{prefix}_ven_co2_conc'] = step.ven_co2_conc
    row[f'{prefix}_art_o2_conc'] = step.art_o2_conc
    row[f'{prefix}_art_co2_conc'] = step.art_co2_conc
    row[f'{prefix}_rx_po2'] = step.rx_po2
    row[f'{prefix}_rx_pco2'] = step.rx_pco2


def flatten_example_to_row(example: LabeledExample) -> dict:
    """Flatten a labeled example to a single CSV row with trajectory features."""
    row = {}

    # Patient demographics
    row['patient_id'] = example.patient.patient_id
    row['age'] = example.patient.age
    row['weight'] = example.patient.weight
    row['height'] = example.patient.height
    row['sex'] = 1 if example.patient.sex == 'male' else 0
    row['bsa'] = example.patient.bsa

    # Respiratory condition
    row['ards_severity'] = {'mild': 0, 'moderate': 1, 'severe': 2}[example.patient.ards_severity]
    row['etiology'] = example.patient.etiology
    row['days_on_ecmo'] = example.patient.days_on_ecmo
    row['lung_compliance'] = example.patient.lung_compliance
    row['pf_ratio_baseline'] = example.patient.pf_ratio_baseline
    row['has_copd'] = 1 if example.patient.has_copd else 0
    row['has_pulmonary_fibrosis'] = 1 if example.patient.has_pulmonary_fibrosis else 0
    row['recovery_rate'] = {'slow': 0, 'medium': 1, 'fast': 2}[example.patient.recovery_rate]
    row['initial_ards_severity'] = (example.patient.initial_ards_severity_left +
                                     example.patient.initial_ards_severity_right) / 2

    # Protocol tracking
    row['protocol_phase_reached'] = example.protocol_phase_reached
    # v2 provenance
    row['injury_mode'] = example.injury_mode
    row['entry_ards_severity_left'] = example.entry_ards_severity_left
    row['entry_ards_severity_right'] = example.entry_ards_severity_right
    row['entry_ards_severity'] = (example.entry_ards_severity_left + example.entry_ards_severity_right) / 2
    row['trial_checkpoints_min'] = '/'.join(str(int(m)) for m in example.trial_checkpoints_min)
    row['trial_off_minutes'] = int(example.trial_checkpoints_min[-1])
    row['ecmo_actuation'] = example.ecmo_actuation
    row['protocol'] = example.protocol
    if example.protocol == 'elso' and example.elso:
        e = example.elso
        row['blood_flow_L_min'] = e['blood_flow_L_min']
        row['sweep_full_L_min'] = e['sweep_full_L_min']
        row['patient_fio2'] = e['patient_fio2']
        row['ambient_o2_fraction_readback'] = e.get('ambient_o2_readback', '')
        row['gasoff_refresh_s'] = e.get('gasoff_refresh_s') if e.get('gasoff_refresh_s') else 0
        row['step_minutes'] = e['step_minutes']
        row['pulse_patient_model'] = e.get('patient_model', 'file')
        cc = bool(e.get('comorbidity_conditions', False)) and e.get('patient_model') == 'profile'
        row['pulse_copd_condition'] = int(cc and example.patient.has_copd)
        row['pulse_fibrosis_condition'] = int(cc and example.patient.has_pulmonary_fibrosis)

    # Pre-ECMO vitals
    pre = example.pre_ecmo
    row['baseline_spo2'] = pre.spo2
    row['baseline_pao2'] = pre.pao2
    row['baseline_paco2'] = pre.paco2
    row['baseline_pvo2'] = pre.pvo2
    row['baseline_ph'] = pre.blood_ph
    row['baseline_rr'] = pre.respiration_rate
    row['baseline_pf_ratio'] = pre.pf_ratio
    row['baseline_hr'] = pre.heart_rate
    row['baseline_map'] = pre.map
    row['baseline_shunt_fraction'] = pre.shunt_fraction
    row['baseline_svo2'] = pre.svo2
    row['baseline_cao2'] = pre.cao2
    row['baseline_cvo2'] = pre.cvo2
    row['baseline_av_o2_diff'] = pre.av_o2_diff
    row['baseline_hemoglobin'] = pre.hemoglobin
    # Extended hemodynamic and biochemical (baseline)
    row['baseline_cardiac_index'] = pre.cardiac_index
    row['baseline_cvp'] = pre.cvp
    row['baseline_pcwp'] = pre.pcwp
    row['baseline_pulse_pressure'] = pre.pulse_pressure
    row['baseline_lactate'] = pre.lactate
    row['baseline_creatinine'] = pre.creatinine

    # During ECMO - vitals organized by protocol phase
    # Initialize all possible columns with default values to ensure consistent row structure
    prev_spo2 = pre.spo2
    prev_pao2 = pre.pao2
    prev_shunt = pre.shunt_fraction
    prev_pp = pre.pulse_pressure
    prev_lactate = pre.lactate

    # Define all expected steps - these will ALL be present in every row
    all_flow_levels = [5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0]
    all_sweep_levels = [75, 50, 25, 0]  # 100% is implicit at start
    all_fdo2_levels = [90, 80, 70, 60, 50, 40, 30, 21]
    all_trial_checkpoints = [15, 30, 60, 120]

    # Initialize all columns with NaN (to be filled if data exists)
    for flow in all_flow_levels:
        flow_key = f"bf_{flow:.1f}L".replace('.', '_')
        _init_step_features(row, flow_key)

    for sweep_pct in all_sweep_levels:
        sweep_key = f"sg_{sweep_pct}pct"
        _init_step_features(row, sweep_key)
        row[f'{sweep_key}_sweep_gas_level'] = np.nan

    for fdo2_pct in all_fdo2_levels:
        fdo2_key = f"fdo2_{fdo2_pct}pct"
        _init_step_features(row, fdo2_key)
        row[f'{fdo2_key}_fdo2'] = np.nan

    for checkpoint in all_trial_checkpoints:
        trial_key = f"trial_{checkpoint}min"
        _init_step_features(row, trial_key)

    # Separate steps by protocol phase
    blood_flow_steps = [s for s in example.during_ecmo_steps if s.protocol_step == 'blood_flow']
    sweep_gas_steps = [s for s in example.during_ecmo_steps if s.protocol_step == 'sweep_gas']
    fdo2_steps = [s for s in example.during_ecmo_steps if s.protocol_step == 'fdo2']

    # Fill in blood flow reduction phase data
    for step in blood_flow_steps:
        flow_key = f"bf_{step.ecmo_flow:.1f}L".replace('.', '_')
        _add_step_features(row, flow_key, step, prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate)
        prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = (
            step.spo2, step.pao2, step.shunt_fraction, step.pulse_pressure, step.lactate
        )

    # Fill in sweep gas reduction phase data
    elso = getattr(example, 'protocol', 'v1') == 'elso'
    # ELSO order is flow -> FdO2 -> sweep -> trial, so per-step *_delta columns must chain in
    # that order (v1 chains flow -> sweep -> FdO2 -> trial and is left untouched).
    _prev_after_flow = (prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate)
    if elso and fdo2_steps:
        _f = fdo2_steps[-1]
        prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = (
            _f.spo2, _f.pao2, _f.shunt_fraction, _f.pulse_pressure, _f.lactate)
    for i, step in enumerate(sweep_gas_steps):
        if elso:   # key by the sweep actually applied (positional mapping is v1-only)
            sweep_key = f"sg_{int(round(step.sweep_gas_level * 100))}pct"
            if f'{sweep_key}_spo2' not in row:
                _init_step_features(row, sweep_key)
            _add_step_features(row, sweep_key, step, prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate)
            row[f'{sweep_key}_sweep_gas_level'] = step.sweep_gas_level
            prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = (
                step.spo2, step.pao2, step.shunt_fraction, step.pulse_pressure, step.lactate)
            continue
        if i < len(all_sweep_levels):
            sweep_key = f"sg_{all_sweep_levels[i]}pct"
            _add_step_features(row, sweep_key, step, prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate)
            row[f'{sweep_key}_sweep_gas_level'] = step.sweep_gas_level
            prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = (
                step.spo2, step.pao2, step.shunt_fraction, step.pulse_pressure, step.lactate
            )

    # Fill in FdO2 reduction phase data
    if elso:
        _prev_after_sweep = (prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate)
        prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = _prev_after_flow
    for step in fdo2_steps:
        fdo2_pct = int(round(step.fdo2 * 100)) if elso else int(step.fdo2 * 100)
        fdo2_key = f"fdo2_{fdo2_pct}pct"
        if fdo2_pct in all_fdo2_levels:
            _add_step_features(row, fdo2_key, step, prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate)
            row[f'{fdo2_key}_fdo2'] = step.fdo2
            prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = (
                step.spo2, step.pao2, step.shunt_fraction, step.pulse_pressure, step.lactate
            )

    # Fill in trial off phase data
    if elso and sweep_gas_steps:
        prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = _prev_after_sweep
    for i, step in enumerate(example.trial_off_steps):
        if i < len(all_trial_checkpoints):
            trial_key = f"trial_{all_trial_checkpoints[i]}min"
            _add_step_features(row, trial_key, step, prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate)
            prev_spo2, prev_pao2, prev_shunt, prev_pp, prev_lactate = (
                step.spo2, step.pao2, step.shunt_fraction, step.pulse_pressure, step.lactate
            )

    # Post-ECMO vitals (comprehensive weaning criteria)
    post = example.post_ecmo
    # Respiratory
    row['final_spo2'] = post.spo2
    row['final_pao2'] = post.pao2
    row['final_paco2'] = post.paco2
    row['final_pvo2'] = post.pvo2
    row['final_pf_ratio'] = post.pf_ratio
    row['final_rr'] = post.respiration_rate
    row['final_ph'] = post.blood_ph
    # Core cardiovascular
    row['final_hr'] = post.heart_rate
    row['final_map'] = post.map
    row['final_cardiac_output'] = post.cardiac_output
    # Extended hemodynamic (weaning criteria)
    row['final_cardiac_index'] = post.cardiac_index
    row['final_cvp'] = post.cvp
    row['final_pcwp'] = post.pcwp
    row['final_pulse_pressure'] = post.pulse_pressure
    row['final_stroke_volume'] = post.stroke_volume
    row['final_ejection_fraction'] = post.ejection_fraction
    # Biochemical markers
    row['final_lactate'] = post.lactate
    row['final_creatinine'] = post.creatinine
    # ARDS state
    row['final_ards_severity'] = post.current_ards_severity
    # Stability
    row['final_resp_stable'] = 1 if post.respiratory_stable else 0
    row['final_hemo_stable'] = 1 if post.hemodynamic_stable else 0
    # Shunt and oxygen delivery
    row['final_shunt_fraction'] = post.shunt_fraction
    row['final_svo2'] = post.svo2
    row['final_cao2'] = post.cao2
    row['final_av_o2_diff'] = post.av_o2_diff

    # Overall trajectory features (baseline → post-ECMO improvement)
    row['ards_improvement'] = pre.current_ards_severity - post.current_ards_severity
    row['spo2_improvement'] = post.spo2 - pre.spo2
    row['pao2_improvement'] = post.pao2 - pre.pao2
    row['shunt_improvement'] = pre.shunt_fraction - post.shunt_fraction  # Decrease is good
    row['lactate_improvement'] = pre.lactate - post.lactate  # Decrease is good
    row['pulse_pressure_improvement'] = post.pulse_pressure - pre.pulse_pressure  # Increase is good

    # Max drops/changes during entire weaning protocol (all phases)
    all_steps = example.during_ecmo_steps + example.trial_off_steps
    if len(all_steps) >= 2:
        max_spo2_drop = 0
        max_hr_increase = 0
        min_pp_change = 0  # Most negative change in pulse pressure
        max_lactate_increase = 0
        for i in range(1, len(all_steps)):
            spo2_drop = all_steps[i-1].spo2 - all_steps[i].spo2
            hr_increase = all_steps[i].heart_rate - all_steps[i-1].heart_rate
            pp_change = all_steps[i].pulse_pressure - all_steps[i-1].pulse_pressure
            lactate_change = all_steps[i].lactate - all_steps[i-1].lactate
            max_spo2_drop = max(max_spo2_drop, spo2_drop)
            max_hr_increase = max(max_hr_increase, hr_increase)
            min_pp_change = min(min_pp_change, pp_change)  # Negative = bad (decreasing PP)
            max_lactate_increase = max(max_lactate_increase, lactate_change)
        row['max_spo2_drop_during_wean'] = max_spo2_drop
        row['max_hr_increase_during_wean'] = max_hr_increase
        row['min_pp_change_during_wean'] = min_pp_change  # Negative values are concerning
        row['max_lactate_increase_during_wean'] = max_lactate_increase
    else:
        row['max_spo2_drop_during_wean'] = 0
        row['max_hr_increase_during_wean'] = 0
        row['min_pp_change_during_wean'] = 0
        row['max_lactate_increase_during_wean'] = 0

    # Stability at minimum flow (2 L/min) at end of blood flow reduction - key predictor
    blood_flow_steps = [s for s in example.during_ecmo_steps if s.protocol_step == 'blood_flow']
    if blood_flow_steps:
        lowest_bf = blood_flow_steps[-1]
        row['spo2_at_min_flow'] = lowest_bf.spo2
        row['pao2_at_min_flow'] = lowest_bf.pao2
        row['pf_at_min_flow'] = lowest_bf.pf_ratio
        row['stable_at_min_flow'] = 1 if (lowest_bf.respiratory_stable and lowest_bf.hemodynamic_stable) else 0

    # Trial off stability - key predictors
    if example.trial_off_steps:
        # Final trial checkpoint (120 min)
        final_trial = example.trial_off_steps[-1]
        row['trial_final_spo2'] = final_trial.spo2
        row['trial_final_pao2'] = final_trial.pao2
        row['trial_final_paco2'] = final_trial.paco2
        row['trial_final_pf_ratio'] = final_trial.pf_ratio
        row['trial_final_ph'] = final_trial.blood_ph
        row['trial_final_map'] = final_trial.map
        row['trial_stable'] = 1 if (final_trial.respiratory_stable and final_trial.hemodynamic_stable) else 0

        # Check for deterioration during trial
        if len(example.trial_off_steps) >= 2:
            first_trial = example.trial_off_steps[0]
            row['trial_spo2_change'] = final_trial.spo2 - first_trial.spo2
            row['trial_paco2_change'] = final_trial.paco2 - first_trial.paco2
            row['trial_map_change'] = final_trial.map - first_trial.map
    else:
        row['trial_final_spo2'] = 0
        row['trial_final_pao2'] = 0
        row['trial_final_paco2'] = 0
        row['trial_final_pf_ratio'] = 0
        row['trial_final_ph'] = 0
        row['trial_final_map'] = 0
        row['trial_stable'] = 0
        row['trial_spo2_change'] = 0
        row['trial_paco2_change'] = 0
        row['trial_map_change'] = 0

    # Outcome
    row['weaning_success'] = 1 if example.weaning_success else 0
    row['failure_reason'] = example.failure_reason or ''

    return row


def generate_dataset(
    n_samples: int = 500,
    output_path: str = None,
) -> List[dict]:
    """Generate a complete labeled dataset for VV-ECMO weaning."""
    if output_path is None:
        output_path = '/Users/yamanalrifai/ecmo-weaning-system/data/vv_ecmo_weaning_dataset.csv'

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    simulator = PulseSimulator()
    rows = []

    print(f"Generating {n_samples} VV-ECMO weaning examples...")
    print(f"Mode: {'Pulse Engine' if PULSE_AVAILABLE else 'Synthetic Simulation'}")

    success_count = 0
    failure_count = 0

    for i in range(n_samples):
        patient_id = f"VV_{i+1:04d}"

        try:
            example = generate_single_example(patient_id, simulator)
            row = flatten_example_to_row(example)
            rows.append(row)

            if example.weaning_success:
                success_count += 1
                print(f"  [{i+1}/{n_samples}] {patient_id}: SUCCESS (phase: {example.protocol_phase_reached})")
            else:
                failure_count += 1
                print(f"  [{i+1}/{n_samples}] {patient_id}: FAILED - {example.failure_reason}")

            if (i + 1) % 50 == 0:
                print(f"\n  === Progress: {i+1}/{n_samples} examples "
                      f"(Success: {success_count}, Failure: {failure_count}) ===\n")

        except Exception as e:
            print(f"Error generating example {patient_id}: {e}")
            continue

    # Write to CSV
    if rows:
        fieldnames = list(rows[0].keys())

        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"\nDataset saved to: {output_path}")
        print(f"Total examples: {len(rows)}")
        print(f"Success rate: {success_count / len(rows) * 100:.1f}%")
        print(f"Failure rate: {failure_count / len(rows) * 100:.1f}%")

        # Print failure reason distribution
        if failure_count > 0:
            print("\nFailure reason distribution:")
            failure_reasons = {}
            for row in rows:
                if row['weaning_success'] == 0:
                    reason = row['failure_reason']
                    failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
                print(f"  {reason}: {count} ({count/failure_count*100:.1f}%)")

        # Print recovery rate distribution
        print("\nRecovery rate distribution:")
        for rate in [0, 1, 2]:
            rate_name = {0: 'slow', 1: 'medium', 2: 'fast'}[rate]
            count = sum(1 for r in rows if r['recovery_rate'] == rate)
            if count > 0:
                success = sum(1 for r in rows if r['recovery_rate'] == rate and r['weaning_success'] == 1)
                print(f"  {rate_name}: {count} patients, {success}/{count} success ({success/count*100:.0f}%)")

        # Print protocol phase reached distribution
        print("\nProtocol phase reached distribution:")
        phase_counts = {}
        for row in rows:
            phase = row.get('protocol_phase_reached', 'unknown')
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
        for phase, count in sorted(phase_counts.items()):
            pct = count / len(rows) * 100
            success_in_phase = sum(1 for r in rows if r.get('protocol_phase_reached') == phase and r['weaning_success'] == 1)
            print(f"  {phase}: {count} ({pct:.1f}%), {success_in_phase} successful")

    return rows


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Generate labeled VV-ECMO weaning dataset using Pulse'
    )
    parser.add_argument(
        '-n', '--n-samples',
        type=int,
        default=500,
        help='Number of samples to generate (default: 500)'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='/Users/yamanalrifai/ecmo-weaning-system/data/vv_ecmo_weaning_dataset.csv',
        help='Output CSV file path'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducibility'
    )

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    generate_dataset(
        n_samples=args.n_samples,
        output_path=args.output,
    )


if __name__ == '__main__':
    main()
