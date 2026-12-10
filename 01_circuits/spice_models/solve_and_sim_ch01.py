"""Zero-token analytical solver, IPC-2221A calculator, and Ngspice verifier for Chapter 1."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SPICE_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SPICE_DIR.parents[1]
SCRATCH_DIR = Path(
    r"C:\Users\rodro\.gemini\antigravity\brain\5ad6c1a0-3375-49f1-85aa-0f665d1b8d3c\scratch"
)
sys.path.insert(0, str(SPICE_DIR))

from ngspice_engine import run_netlist  # noqa: E402


def solve_thevenin_2x2(
    ic_low: float, ic_high: float, v_out_low: float, v_out_high: float, v_cc: float
) -> dict[str, float]:
    """Solve exact 2x2 Thevenin system and physical resistor divider (R_A, R_B)."""
    r_th = (v_out_high - v_out_low) / (ic_high - ic_low)
    v_th = v_out_low - ic_low * r_th
    feasible = 0.0 < v_th < v_cc
    if feasible:
        r_a = r_th * (v_cc / v_th)
        r_b = r_th * (v_cc / (v_cc - v_th))
    else:
        r_a = float("nan")
        r_b = float("nan")
    return {
        "R_th_ohm": r_th,
        "V_th_V": v_th,
        "R_A_ohm": r_a,
        "R_B_ohm": r_b,
        "feasible": feasible,
    }


def eval_divider_output(ic: float, r_a: float, r_b: float, v_cc: float, v_ce_sat: float = 0.2) -> float:
    v_th = v_cc * (r_b / (r_a + r_b))
    r_th = (r_a * r_b) / (r_a + r_b)
    return min(v_cc - v_ce_sat, v_th + ic * r_th)


def ipc2221_trace_width_mm(current_a: float, delta_t_c: float = 10.0, copper_oz: float = 1.0, internal: bool = False) -> float:
    """IPC-2221A trace width in mm for given current, temp rise (C), and copper weight (oz)."""
    k = 0.024 if internal else 0.048
    b = 0.44
    c = 0.725
    area_sq_mils = (current_a / (k * (delta_t_c ** b))) ** (1.0 / c)
    thickness_mils = copper_oz * 1.378  # 1 oz = 35 um = 1.378 mil
    width_mils = area_sq_mils / thickness_mils
    return width_mils * 0.0254


def compute_all_metrics() -> dict:
    # Field side (Methods 1, 2, 3)
    c_filt = 10e-6
    fc_target = 6.0
    r_filt_exact = 1.0 / (2.0 * math.pi * fc_target * c_filt)
    r_filt_e24 = 2700.0
    fc_actual = 1.0 / (2.0 * math.pi * r_filt_e24 * c_filt)

    # Method 1 (Datasheet Table: Vf=1.30 V, CTR_typ=50%, CTR_min=20%)
    vf_m1 = 1.30
    r_tot_m1_exact = (24.0 - vf_m1) / 0.005  # 4540 Ohm
    r_led_m1_exact = r_tot_m1_exact - r_filt_exact

    # Method 2 (Datasheet Curve 25C: Vf=1.13 V)
    vf_m2 = 1.13
    r_tot_m2_exact = (24.0 - vf_m2) / 0.005  # 4574 Ohm
    r_led_m2_exact = r_tot_m2_exact - r_filt_exact

    # Method 3 (Empirical-Analytical with E24 selection: R101=2.7k, R102=2.0k -> R_tot=4.7k)
    r_led_e24 = 2000.0
    r_tot_e24 = r_filt_e24 + r_led_e24
    vf_real = 1.13
    if_vals = {
        v: max(0.0, (v - vf_real) / r_tot_e24) for v in (5.0, 11.0, 15.0, 24.0, 30.0)
    }
    p_r101_24 = (if_vals[24.0] ** 2) * r_filt_e24
    p_r101_30 = (if_vals[30.0] ** 2) * r_filt_e24
    p_r102_30 = (if_vals[30.0] ** 2) * r_led_e24

    # Real bench optocoupler CTR = 80% -> Ic_sc
    ctr_real = 0.80
    ic_low_real = ctr_real * if_vals[5.0]
    ic_high_real = ctr_real * if_vals[15.0]

    # Compare Methods 1, 2, 3 targeting V_out_low=1.30 V (@5V), V_out_high=3.60 V (@15V) on Vcc=5.0 V
    # Method 1 uses Table CTR_min=20% and CTR_typ=50% with Vf=1.30 V, R_tot=4540
    if5_m1 = (5.0 - vf_m1) / r_tot_m1_exact
    if15_m1 = (15.0 - vf_m1) / r_tot_m1_exact
    m1_min = solve_thevenin_2x2(0.20 * if5_m1, 0.20 * if15_m1, 1.30, 3.60, 5.0)
    m1_typ = solve_thevenin_2x2(0.50 * if5_m1, 0.50 * if15_m1, 1.30, 3.60, 5.0)

    # Method 2 uses Graph 25C Vf=1.13 V, R_tot=4574, and curve-scaled NCTR (~0.45 at 5V, ~0.68 at 15V of CTR_typ=50% -> 22.5% and 34%)
    if5_m2 = (5.0 - vf_m2) / r_tot_m2_exact
    if15_m2 = (15.0 - vf_m2) / r_tot_m2_exact
    m2_curve = solve_thevenin_2x2(0.225 * if5_m2, 0.34 * if15_m2, 1.30, 3.60, 5.0)

    # Method 3 exact & E24 snapped (R103=16k, R104=1.5k) on Vcc = 5.0 V
    m3_5v = solve_thevenin_2x2(ic_low_real, ic_high_real, 1.30, 3.60, 5.0)
    r103_e24, r104_e24 = 16000.0, 1500.0
    vout5_m3_e24 = eval_divider_output(ic_low_real, r103_e24, r104_e24, 5.0)
    vout15_m3_e24 = eval_divider_output(ic_high_real, r103_e24, r104_e24, 5.0)
    vout24_m3_e24 = eval_divider_output(ctr_real * if_vals[24.0], r103_e24, r104_e24, 5.0)

    # What happens on the physical 80%-CTR bench if M1-typ or M1-min resistors are installed?
    vout5_m1_typ_on_real = eval_divider_output(ic_low_real, m1_typ["R_A_ohm"], m1_typ["R_B_ohm"], 5.0)
    vout15_m1_typ_on_real = eval_divider_output(ic_high_real, m1_typ["R_A_ohm"], m1_typ["R_B_ohm"], 5.0)
    vout5_m1_min_on_real = eval_divider_output(ic_low_real, m1_min["R_A_ohm"], m1_min["R_B_ohm"], 5.0)
    vout15_m1_min_on_real = eval_divider_output(ic_high_real, m1_min["R_A_ohm"], m1_min["R_B_ohm"], 5.0)

    # Method 3 for 3.3 V MCU (ESP32): V_out_low=0.85 V, V_out_high=2.45 V -> E24 R_A=13k, R_B=1.0k
    m3_3v3 = solve_thevenin_2x2(ic_low_real, ic_high_real, 0.85, 2.45, 3.3)
    vout5_3v3_e24 = eval_divider_output(ic_low_real, 13000.0, 1000.0, 3.3)
    vout15_3v3_e24 = eval_divider_output(ic_high_real, 13000.0, 1000.0, 3.3)

    # IPC-2221A trace widths (1 oz Cu, dT = 10 C)
    ipc_widths = {
        "1ch_5mA_ext_mm": ipc2221_trace_width_mm(0.005, 10.0, 1.0, False),
        "16ch_80mA_ext_mm": ipc2221_trace_width_mm(0.080, 10.0, 1.0, False),
        "bus_2A_ext_mm": ipc2221_trace_width_mm(2.0, 10.0, 1.0, False),
        "bus_2A_int_mm": ipc2221_trace_width_mm(2.0, 10.0, 1.0, True),
    }

    return {
        "input_stage": {
            "R_filt_exact_ohm": r_filt_exact,
            "R101_e24_ohm": r_filt_e24,
            "fc_actual_Hz": fc_actual,
            "R_led_m2_exact_ohm": r_led_m2_exact,
            "R102_e24_ohm": r_led_e24,
            "R_tot_e24_ohm": r_tot_e24,
            "If_mA": {str(int(k)): v * 1e3 for k, v in if_vals.items()},
            "P_R101_24V_W": p_r101_24,
            "P_R101_30V_W": p_r101_30,
            "P_R102_30V_W": p_r102_30,
        },
        "ic_real_mA": {"at_5V": ic_low_real * 1e3, "at_15V": ic_high_real * 1e3},
        "method_1_min": m1_min,
        "method_1_typ": m1_typ,
        "method_2_curve": m2_curve,
        "method_3_5V": m3_5v,
        "method_3_5V_e24": {
            "R103_ohm": r103_e24,
            "R104_ohm": r104_e24,
            "V_th_V": 5.0 * (r104_e24 / (r103_e24 + r104_e24)),
            "R_th_ohm": (r103_e24 * r104_e24) / (r103_e24 + r104_e24),
            "Vout_5V": vout5_m3_e24,
            "Vout_15V": vout15_m3_e24,
            "Vout_24V": vout24_m3_e24,
        },
        "m1_on_real_80pct_opto": {
            "m1_typ_Vout_5V": vout5_m1_typ_on_real,
            "m1_typ_Vout_15V": vout15_m1_typ_on_real,
            "m1_min_Vout_5V": vout5_m1_min_on_real,
            "m1_min_Vout_15V": vout15_m1_min_on_real,
        },
        "method_3_3V3": m3_3v3,
        "method_3_3V3_e24": {
            "RA_ohm": 13000.0,
            "RB_ohm": 1000.0,
            "Vout_5V": vout5_3v3_e24,
            "Vout_15V": vout15_3v3_e24,
        },
        "ipc2221a_widths": ipc_widths,
    }


def plot_dc_transfer(metrics: dict) -> dict[str, float]:
    base_cir = SPICE_DIR / "ch01_dc_input.cir"
    base_text = base_cir.read_text(encoding="utf-8")

    # 1. Method 3 E24 design (R103=16k, R104=1.5k) at nominal 80% CTR
    res_m3 = run_netlist(base_cir, analysis_cmd="run")
    vf_m3 = res_m3["data"]["v(v-sweep)"]
    vout_m3 = res_m3["data"]["v(n_out)"]

    # 2. Method 1 Typical (CTR=50%) resistors evaluated on physical 80% CTR optocoupler
    m1_t = metrics["method_1_typ"]
    tmp_m1t = SPICE_DIR / "_tmp_ch01_m1t.cir"
    tmp_m1t.write_text(
        base_text.replace("R103 N_VCC N_OUT 16k", f"R103 N_VCC N_OUT {m1_t['R_A_ohm']:.1f}")
        .replace("R104 N_OUT 0 1.5k", f"R104 N_OUT 0 {m1_t['R_B_ohm']:.1f}"),
        encoding="utf-8",
    )
    try:
        res_m1t = run_netlist(tmp_m1t, analysis_cmd="run")
    finally:
        tmp_m1t.unlink(missing_ok=True)

    # 3. Method 3 E24 design under worst-case aged 50% CTR
    tmp_aged = SPICE_DIR / "_tmp_ch01_aged.cir"
    tmp_aged.write_text(base_text.replace(".param CTR=0.80", ".param CTR=0.50"), encoding="utf-8")
    try:
        res_aged = run_netlist(tmp_aged, analysis_cmd="run")
    finally:
        tmp_aged.unlink(missing_ok=True)

    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=150)
    ax.axvspan(0, 5, color="#e8f5e9", alpha=0.65, label="IEC 61131-2 Logic 0 (0–5 V)")
    ax.axvspan(5, 15, color="#fff8e1", alpha=0.65, label="Indeterminate Zone (5–15 V)")
    ax.axvspan(15, 30, color="#e3f2fd", alpha=0.65, label="IEC 61131-2 Logic 1 (15–30 V)")

    ax.plot(
        res_m1t["data"]["v(v-sweep)"],
        res_m1t["data"]["v(n_out)"],
        color="#d62728",
        linestyle="--",
        linewidth=1.9,
        label="Method 1 Resistors (Datasheet Typ CTR=50%) on Real 80% Opto",
    )
    ax.plot(
        vf_m3,
        vout_m3,
        color="#1f77b4",
        linestyle="-",
        linewidth=2.3,
        label="Method 3 E24 Design (R103=16 k$\\Omega$, R104=1.5 k$\\Omega$, Real 80% CTR)",
    )
    ax.plot(
        res_aged["data"]["v(v-sweep)"],
        res_aged["data"]["v(n_out)"],
        color="#7f7f7f",
        linestyle="-.",
        linewidth=1.7,
        label="Method 3 E24 Design at Aged CTR=50%",
    )

    ax.axhline(1.5, color="#2e7d32", linestyle=":", linewidth=1.2, label=r"5 V CMOS $V_{IL,\max} = 1.5\ \mathrm{V}$")
    ax.axhline(3.0, color="#1565c0", linestyle=":", linewidth=1.2, label=r"5 V CMOS $V_{IH,\min} = 3.0\ \mathrm{V}$")

    # Annotate exact 5V & 15V points on Method 3
    idx5 = int(np.argmin(np.abs(vf_m3 - 5.0)))
    idx15 = int(np.argmin(np.abs(vf_m3 - 15.0)))
    ax.scatter([5.0, 15.0], [vout_m3[idx5], vout_m3[idx15]], color="#1f77b4", zorder=5, s=42)
    ax.annotate(
        f"(5 V, {vout_m3[idx5]:.2f} V)",
        xy=(5.0, vout_m3[idx5]),
        xytext=(5.8, vout_m3[idx5] - 0.55),
        fontsize=8.5,
        arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 0.9},
    )
    ax.annotate(
        f"(15 V, {vout_m3[idx15]:.2f} V)",
        xy=(15.0, vout_m3[idx15]),
        xytext=(16.0, vout_m3[idx15] - 0.65),
        fontsize=8.5,
        arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 0.9},
    )

    ax.set_title("Chapter 1: Non-Inverting Thévenin Transfer Curve (Method 3 vs. Method 1)")
    ax.set_xlabel(r"Field Input Voltage $V_{\mathrm{FIELD}}$ (V)")
    ax.set_ylabel(r"Conditioned MCU Input $V_{\mathrm{DI\_MCU\_0}}$ (V)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 5.3)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.94)
    fig.tight_layout()

    fig_dir = WORKSPACE_ROOT / "01_circuits" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "ch01_thevenin_transfer.pdf")
    fig.savefig(fig_dir / "ch01_thevenin_transfer.svg")
    plt.close(fig)

    return {
        "spice_m3_at_5V": float(vout_m3[idx5]),
        "spice_m3_at_15V": float(vout_m3[idx15]),
        "spice_m3_at_24V": float(vout_m3[int(np.argmin(np.abs(vf_m3 - 24.0)))]),
        "spice_m1t_at_5V": float(res_m1t["data"]["v(n_out)"][idx5]),
        "spice_m1t_at_15V": float(res_m1t["data"]["v(n_out)"][idx15]),
    }


def plot_rc_transient() -> None:
    base_cir = SPICE_DIR / "ch01_dc_input.cir"
    base_text = base_cir.read_text(encoding="utf-8")

    # Replace DC VFIELD with noisy step + 12 ms contact bounce + 1 kHz 4 Vpp EMI hum
    # Pulse transitions from 0V to 24V at t=10ms, bounces twice in 10..22ms, plus 2V sin(2*pi*1k*t)
    tran_text = base_text.replace(
        "VFIELD N_FIELD FIELD_GND DC 24",
        "V_STEP N_STEP FIELD_GND PWL(0 0 10m 0 10.1m 24 13m 24 13.1m 0 16m 0 16.1m 24 19m 24 19.1m 0 22m 0 22.1m 24 120m 24)\n"
        "V_NOISE N_FIELD N_STEP SIN(0 2.0 1000)",
    ).replace(".dc VFIELD 0 30 0.25", ".tran 0.2m 120m")

    tmp_tran = SPICE_DIR / "_tmp_ch01_tran.cir"
    tmp_tran.write_text(tran_text, encoding="utf-8")
    try:
        res = run_netlist(tmp_tran, analysis_cmd="run")
    finally:
        tmp_tran.unlink(missing_ok=True)

    t_ms = res["data"]["time"] * 1e3
    v_field = res["data"]["v(n_field)"]
    v_filt = res["data"]["v(n_filt)"]
    v_out = res["data"]["v(n_out)"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.8), sharex=True, dpi=150)
    ax1.plot(t_ms, v_field, color="#bdbdbd", linewidth=1.1, label=r"Raw Field $V_{\mathrm{FIELD}}$ (24 V + Bounce + 1 kHz Hum)")
    ax1.plot(t_ms, v_filt, color="#ff7f0e", linewidth=2.0, label=r"Filtered Node $V_{\mathrm{FILT}}$ ($R_{101}=2.7\ \mathrm{k}\Omega$, $C_{101}=10\ \mu\mathrm{F}$, $f_c=5.9\ \mathrm{Hz}$)")
    ax1.set_ylabel("Field Voltage (V)")
    ax1.set_title("Chapter 1: 6 Hz RC Debounce & High-Frequency EMI Rejection (Ngspice Transient)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.94)

    ax2.plot(t_ms, v_out, color="#1f77b4", linewidth=2.1, label=r"Conditioned MCU Input $V_{\mathrm{DI\_MCU\_0}}$")
    ax2.axhline(3.0, color="#1565c0", linestyle=":", linewidth=1.2, label=r"CMOS $V_{IH,\min} = 3.0\ \mathrm{V}$")
    ax2.axhline(1.5, color="#2e7d32", linestyle=":", linewidth=1.2, label=r"CMOS $V_{IL,\max} = 1.5\ \mathrm{V}$")
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("MCU Input (V)")
    ax2.set_ylim(0, 5.3)
    ax2.set_xlim(0, 120)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.94)

    fig.tight_layout()
    fig_dir = WORKSPACE_ROOT / "01_circuits" / "figures"
    fig.savefig(fig_dir / "ch01_rc_debounce_transient.pdf")
    fig.savefig(fig_dir / "ch01_rc_debounce_transient.svg")
    plt.close(fig)


def main() -> None:
    metrics = compute_all_metrics()
    spice_points = plot_dc_transfer(metrics)
    plot_rc_transient()
    metrics["spice_dc_check"] = spice_points

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_json = SCRATCH_DIR / "ch01_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics -> {out_json}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
