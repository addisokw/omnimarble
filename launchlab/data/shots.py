#!/usr/bin/env python3
"""launchlab.data.shots -- every bench shot in one table.

    python -m launchlab.data.shots            # build results/launchlab/shots.csv, print a summary
    python -m launchlab.data.shots --vbench ../omnimarble-vbench

The bench logs (omnimarble-vbench/logs/) grew one experiment at a time: six CSV layouts, the
console transcript, and conditions (which coil, which rig, what bank voltage) that live only in
file names and docs. This reads them all into one tidy table, one row per ball pass, with the
conditions as columns, so calibration and validation use everything and say what they used.

Conditions a file does not record come from MANIFEST below: (pattern, conditions). Anything set
there is an ASSERTION about the bench, with `cond_src` = "manifest"; values read from the row
itself have `cond_src` = "row". Fix the manifest when it is wrong -- it is the only place.

Columns (SI unless named): source, row, date, rig, coil, cans, c_uf, bank_v, bank_v_src, on_us,
offset_mm, fire_x_mm, leg, kind (shot|roll), v_in, v_last, accel_a, v_out, dv, dv_kind
(raw: v_out - v_in | coil: baseline-subtracted | edge: between the stations' facing ends, baseline-
subtracted), fate, trig, x_gate_coil_mm, v_coil, cond_src.
"""
import argparse
import csv
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
VBENCH = os.path.join(os.path.dirname(REPO), "omnimarble-vbench")
OUT = os.path.join(REPO, "results", "launchlab", "shots.csv")

CAN_UF = 1909.0                      # per can, 100 Hz (firmware/config.py); 5 cans pulse-fit 8370
COLS = ["source", "row", "date", "rig", "coil", "cans", "c_uf", "bank_v", "bank_v_src", "on_us",
        "offset_mm", "fire_x_mm", "leg", "kind", "v_in", "v_last", "accel_a", "v_out", "dv",
        "dv_kind", "fate", "trig", "x_gate_coil_mm", "v_coil", "cond_src"]

# (regex on the file's base name, conditions). First match wins. The kicker rig and the Mk2
# circuit have only ever carried the PCB6L coil on 5 cans; the bank voltage of the November
# kicker runs is not in the CSVs -- 30 V is the campaign's setting (pcbcoil/BRINGUP.md s10).
KICKER = dict(rig="kicker", coil="pcb6l", cans=5, bank_v=30.0)
MANIFEST = [
    (r"^sustain_kicks", dict(rig="urig", coil="by_date")),           # bank_v, cans per row
    (r"^(zcross|zcam)_(fixed_)?(?P<on>500|1000)", dict(KICKER)),
    (r"^(peak|speedmap)_(fixed_)?(?P<on>1500)", dict(KICKER)),
    (r"^knee_(?P<volts>\d+(?:\.\d+)?)v", dict(rig="flat", coil="pcb6l", cans=5)),  # host/kneesweep.py
    (r"^(map30_b\d|firepos_|kicker_|closed_|open_)", dict(KICKER)),  # on_us per row
    (r"^(rolls_|diag_rolls_)", dict(KICKER, kind="roll", on_us=0)),
]
SKIP = re.compile(r"(_rolls\.csv$|_cam\.csv$|^field_|^zstatic|^sustain_runs|^rolls_3v3|^rolls_5v|_spots\.csv$"
                  r"|^zcam_val|^zcross_sample)")     # the last two: tool checks, not data


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def conditions(name):
    for pat, cond in MANIFEST:
        m = re.search(pat, name)
        if m:
            c = dict(cond)
            if "on" in m.groupdict() and m.group("on"):
                c["on_us"] = int(m.group("on"))
            if "volts" in m.groupdict() and m.group("volts"):
                c["bank_v"] = float(m.group("volts"))
            return c
    return None


def blank():
    return {k: None for k in COLS}


def sustain_coil(date):
    """The U-rig's coil by date: the wound 30-turn coil (R15) until the R11 coil's first data
    on 2026-09-27 (docs/PREDICTION_R11_COIL.md, scored that day); the PCB6L from its incoming
    inspection, 2026-10-13 (omnimarble-vbench pcbcoil/BRINGUP.md 2c)."""
    if date < "2026-09-27":
        return "r15"
    return "r11" if date < "2026-10-13" else "pcb6l"


def read_csv_logs(vbench):
    rows, skipped, unknown = [], [], []
    for path in sorted(glob.glob(os.path.join(vbench, "logs", "*.csv"))):
        name = os.path.basename(path)
        if SKIP.search(name):
            skipped.append(name)
            continue
        cond = conditions(name)
        if cond is None:
            unknown.append(name)
            continue
        date = __import__("time").strftime("%Y-%m-%d", __import__("time").localtime(os.path.getmtime(path)))
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rd = csv.DictReader(fh)
            hdr = rd.fieldnames or []
            for i, r in enumerate(rd):
                o = blank()
                o.update(source="logs/" + name, row=i, date=date, cond_src="manifest")
                o.update({k: v for k, v in cond.items() if k in COLS})
                if "run_id" in hdr:                                   # sustain_kicks.csv
                    o["date"] = r["run_id"][:10]
                    o["coil"] = sustain_coil(o["date"])
                    o.update(cans=num(r["cans"]), bank_v=num(r.get("v_bank_fire")) or num(r["bank_pre"]),
                             bank_v_src="row", on_us=num(r["on_us"]), leg=r["leg"], kind="shot",
                             v_in=num(r["v_in"]), v_last=num(r["v_last"]), accel_a=num(r["accel"]),
                             v_out=num(r["v_out"]), dv=num(r["dv"]), dv_kind="raw",
                             fire_x_mm=num(r["fire_x_mm"]), cond_src="row")
                elif "centre_x_mm" in hdr:                            # fire-position sweeps
                    o.update(on_us=num(r["on_us"]), offset_mm=num(r["offset_mm"]),
                             fire_x_mm=num(r["centre_x_mm"]), kind="shot", leg="fwd",
                             v_in=num(r["shot_v_in"]), bank_v_src="manifest",
                             dv=(num(r["coil_dv_mm_s"]) or 0.0) / 1000.0 if num(r["coil_dv_mm_s"]) is not None else None,
                             dv_kind="coil")
                elif "kind" in hdr:                                   # kicker passes (shot / roll)
                    o.update(kind=r["kind"], offset_mm=num(r.get("offset_mm")), fire_x_mm=num(r.get("fire_x_mm")),
                             leg="fwd", v_in=num(r["v_in"]), v_last=num(r.get("v_last")), accel_a=num(r.get("a_A")),
                             v_out=num(r["v_out"]), fate=r.get("fate"), bank_v_src="manifest", dv_kind="raw")
                    if r["kind"] == "roll":
                        o["on_us"] = 0
                    if o["v_in"] is not None and o["v_out"] is not None:
                        o["dv"] = o["v_out"] - o["v_in"]
                elif hdr[:2] == ["v_in", "v_out"]:                    # plain roll baselines
                    o.update(leg="fwd", v_in=num(r["v_in"]), v_out=num(r["v_out"]), bank_v_src="manifest",
                             dv=(num(r["dv_mm_s"]) / 1000.0) if num(r.get("dv_mm_s")) is not None else None,
                             dv_kind="raw")
                else:
                    continue
                if o["cans"]:
                    o["c_uf"] = o["cans"] * CAN_UF
                rows.append(o)
    return rows, skipped, unknown


RE_BANK = re.compile(r"bank pre-fire:\s*([\d.]+) V")
RE_ON = re.compile(r"\bon=(\d+) us")
RE_DATE = re.compile(r"^(\d\d:\d\d:\d\d)")


def read_coilobs(vbench):
    """COILOBS lines in logs/console.log: the Mk2 circuit, PCB6L, with the coil observer's
    reading of where the ball was at the gate. Bank voltage: the last 'bank pre-fire' before it."""
    path = os.path.join(vbench, "logs", "console.log")
    if not os.path.exists(path):
        return []
    rows, bank, pend = [], None, []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            m = RE_BANK.search(ln)
            if m:
                bank = float(m.group(1))
                continue
            k = ln.find("COILOBS|")
            if k >= 0:
                f = ln[k:].strip().split("|")[1:]
                if len(f) < 19:
                    continue
                o = blank()
                o.update(source="logs/console.log", row=len(rows), date="2026-11-17", rig="mk2", coil="pcb6l",
                         cans=5, c_uf=5 * CAN_UF, bank_v=bank, bank_v_src="row", leg="fwd", kind="shot",
                         trig=f[1], v_in=num(f[2]), v_last=num(f[3]), accel_a=num(f[4]), v_coil=num(f[5]),
                         x_gate_coil_mm=num(f[6]), fire_x_mm=num(f[8]), dv=num(f[12]), v_out=num(f[13]),
                         dv_kind="raw", cond_src="row")
                rows.append(o)
                pend.append(o)
                continue
            m = RE_ON.search(ln)
            if m and pend:                     # the shot's own "on=... us" line follows its COILOBS
                for o in pend:
                    o["on_us"] = int(m.group(1))
                pend = []
    return rows


def build(vbench=VBENCH, out=OUT):
    rows, skipped, unknown = read_csv_logs(vbench)
    rows += read_coilobs(vbench)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in COLS})
    return rows, skipped, unknown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vbench", default=VBENCH)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rows, skipped, unknown = build(a.vbench, a.out)
    print("wrote %s: %d passes" % (os.path.relpath(a.out, REPO), len(rows)))
    groups = {}
    for r in rows:
        key = (r["rig"], r["coil"], r["kind"] or "roll", r["leg"])
        g = groups.setdefault(key, dict(n=0, v=set(), on=set(), dv=0, src=set()))
        g["n"] += 1
        if r["bank_v"] is not None:
            g["v"].add(round(r["bank_v"] / 5.0) * 5)
        if r["on_us"] is not None:
            g["on"].add(int(r["on_us"]))
        g["dv"] += r["dv"] is not None
        g["src"].add(r["source"])
    print("%-7s %-6s %-5s %-4s %6s %6s  %-22s %s" % ("rig", "coil", "kind", "leg", "passes", "w/ dv", "bank V (to 5)", "on-times us"))
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        print("%-7s %-6s %-5s %-4s %6d %6d  %-22s %s  [%d file(s)]" % (
            *[str(x) for x in key], g["n"], g["dv"], sorted(g["v"]), sorted(g["on"]), len(g["src"])))
    print("not shot data, skipped: %d files; no manifest entry: %s" % (len(skipped), unknown or "none"))


if __name__ == "__main__":
    main()
