"""Two-stage Miller CMOS op-amp: netlist generation, ngspice execution, measurement extraction.

Topology (all L = 1 um, level-1 Shichman-Hodges models):
  stage 1 : M1/M2 NMOS differential pair, M3/M4 PMOS current-mirror load, M5 tail source
  stage 2 : M6 PMOS common source, M7 NMOS current sink (mirrored from M8)
  compensation : Miller capacitor Cc between the first-stage output and the output node
Bias: RREF sets Iref through diode-connected M8; M5 and M7 mirror it with W5/W8, W7/W8.
"""
import os, subprocess, tempfile, textwrap
import numpy as np

VDD = 3.3
W8 = 4.0          # um, reference device width of the bias mirror
L = 1.0           # um, channel length of every device

MODELS = """\
.model nch nmos level=1 vto=0.7  kp=120u lambda=0.05 gamma=0.4 phi=0.7
.model pch pmos level=1 vto=-0.7 kp=40u  lambda=0.06 gamma=0.5 phi=0.7
"""

SUBCKT = """\
.subckt opamp inp inn out vdd vss
RREF vdd nb {RREF}
M8 nb nb vss vss nch W={W8} L={L}
M5 tail nb vss vss nch W={W5} L={L}
M1 d1 inn tail vss nch W={W1} L={L}
M2 o1 inp tail vss nch W={W1} L={L}
M3 d1 d1 vdd vdd pch W={W3} L={L}
M4 o1 d1 vdd vdd pch W={W3} L={L}
M6 out o1 vdd vdd pch W={W6} L={L}
M7 out nb vss vss nch W={W7} L={L}
CC o1 out {CC}
.ends
"""

def _params(p):
    """Design vector p = [W1, W3, W5, W6, W7 (um), Cc (pF), Rref (kOhm)]."""
    return (f"W1={p[0]:.6g}u W3={p[1]:.6g}u W5={p[2]:.6g}u W6={p[3]:.6g}u "
            f"W7={p[4]:.6g}u CC={p[5]:.6g}p RREF={p[6]:.6g}k W8={W8}u L={L}u")

def ac_netlist(p):
    return textwrap.dedent(f"""\
    * open-loop AC: DC feedback through a 1 GH inductor, AC drive +/-0.5 V
    .param {_params(p)}
    VDD vdd 0 {VDD}
    {SUBCKT}
    X1 a1 a2 ao vdd 0 opamp
    Lbig ao mid 1e9
    Vmid mid 0 dc {VDD/2}
    Vip a1 0 dc {VDD/2} ac 0.5
    Vin a2 0 dc {VDD/2} ac -0.5
    CL ao 0 2p
    {MODELS}
    .control
    op
    print i(VDD)
    ac dec 20 1 1g
    wrdata ac.dat vdb(ao) vp(ao)
    .endc
    .end
    """)

def tran_netlist(p):
    return textwrap.dedent(f"""\
    * closed-loop unity-gain buffer, 0.4 V step (bias point = the real operating point)
    .param {_params(p)}
    VDD vdd 0 {VDD}
    {SUBCKT}
    X1 b1 bo bo vdd 0 opamp
    Vst b1 0 pulse(1.65 2.05 1u 5n 5n 5u 10u)
    CL bo 0 2p
    {MODELS}
    .nodeset v(bo)=1.65 v(x1.o1)=2.0 v(x1.tail)=0.65 v(x1.d1)=2.0 v(x1.nb)=1.0
    .control
    op
    print i(VDD)
    tran 0.2n 3u
    wrdata tr.dat v(bo)
    .endc
    .end
    """)

def _run(netlist, workdir):
    with open(os.path.join(workdir, "run.cir"), "w") as f:
        f.write(netlist)
    r = subprocess.run(["ngspice", "-b", "run.cir"], cwd=workdir,
                       capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr

def _phase_deg(raw_rad):
    """vp() is returned in radians and wrapped to (-pi, pi]; rebuild a monotone curve."""
    ph = np.degrees(np.unwrap(raw_rad))
    return ph

def measure(p):
    """Run both simulations for one design point; return dict of metrics."""
    out = {"gain_db": np.nan, "gbw_mhz": np.nan, "pm_deg": np.nan,
           "power_mw": np.nan, "sr_vus": np.nan, "overshoot": np.nan, "ok": 0}
    with tempfile.TemporaryDirectory() as d:
        log = _run(ac_netlist(p), d)
        if "Error" in log or not os.path.exists(os.path.join(d, "ac.dat")):
            return out
        ac = np.loadtxt(os.path.join(d, "ac.dat"))
        f, g, ph = ac[:, 0], ac[:, 1], _phase_deg(ac[:, 3])
        if np.isnan(g).any() or g[0] < 0:
            return out
        out["gain_db"] = float(g[0])
        below = np.where(g <= 0)[0]
        if len(below) == 0:
            return out
        i = int(below[0])
        if i == 0:
            return out
        f1, f2, g1, g2 = f[i - 1], f[i], g[i - 1], g[i]
        fugf = 10 ** (np.log10(f1) + (g1 - 0) / (g1 - g2) * (np.log10(f2) - np.log10(f1)))
        ph_ugf = np.interp(np.log10(fugf), np.log10(f), ph)
        out["gbw_mhz"] = float(fugf / 1e6)
        out["pm_deg"] = float(180.0 + ph_ugf)
        log2 = _run(tran_netlist(p), d)
        m = [l for l in log2.splitlines() if l.strip().startswith("i(vdd)")]
        if m:
            out["power_mw"] = float(float(m[0].split("=")[1]) * -VDD * 1e3)
        if os.path.exists(os.path.join(d, "tr.dat")):
            tr = np.loadtxt(os.path.join(d, "tr.dat"))
            t, v = tr[:, 0], tr[:, 1]
            v0, vf = v[0], v[-1]
            if abs(vf - 2.05) < 0.12 and abs(v0 - 1.65) < 0.12:   # buffer really settled
                a, b = v0 + 0.1 * (vf - v0), v0 + 0.9 * (vf - v0)
                ta = t[np.argmax(v > a)]
                tb = t[np.argmax(v > b)]
                if tb > ta:
                    out["sr_vus"] = float((b - a) / (tb - ta) / 1e6)
                out["overshoot"] = float((v.max() - vf) / (vf - v0) * 100)
        out["ok"] = int(all(not np.isnan(out[k]) for k in
                            ("gain_db", "gbw_mhz", "pm_deg", "power_mw", "sr_vus")))
    return out
