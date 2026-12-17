#!/usr/bin/env python3

import argparse
import csv
import math
import sys

MASS = 5.972e24

CRUST_KG = (4 * math.pi / 3) * (2900 * (6356000**3 - 6346600**3) + 2600 * (6368000**3 - 6356000**3))

LAYERS = 7
SELECTIONS = ("all", "interior_2h", "outside")
RHO_TOL = 0.05
P_TOL = 0.05
RATIO_TOL = 0.01
MASS_TOL = 0.005


def fail(msg):
    print("ERROR:", msg)
    sys.exit(1)


def parse_float(v, name, step, allow_na=False):
    if v is None or v == "" or (allow_na and v == "NA"):
        if allow_na:
            return None
        fail(f"missing {name} at step {step}")
    try:
        x = float(v)
    except ValueError:
        fail(f"non-numeric {name}={v!r} at step {step}")
    if not math.isfinite(x):
        fail(f"non-finite {name}={v!r} at step {step}")
    return x


def parse_int(v, name, step, allow_na=False):
    if v is None or v == "" or (allow_na and v == "NA"):
        if allow_na:
            return None
        fail(f"missing {name} at step {step}")
    try:
        return int(v)
    except ValueError:
        try:
            f = float(v)
        except ValueError:
            fail(f"non-integer {name}={v!r} at step {step}")
        if not math.isfinite(f) or int(f) != f:
            fail(f"non-integer {name}={v!r} at step {step}")
        return int(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("velocity")
    ap.add_argument("profile")
    ap.add_argument("--min-time", type=float, default=0.0)
    ap.add_argument(
        "--check-crust",
        action="store_true",
        help="also require layer 5 mass within 0.5%% of PREM at each sample",
    )
    ap.add_argument("--body", choices=("earth", "theia"), default="earth")
    ap.add_argument("--particles", type=int, help="expected isolated body count at every snapshot")
    args = ap.parse_args()
    if args.body == "theia" and args.check_crust:
        fail("--check-crust requires Earth")
    layers = LAYERS if args.body == "earth" else 2
    reference_mass = MASS if args.body == "earth" else 5.9722e23
    max_crust_error = 0.0

    if not math.isfinite(args.min_time) or args.min_time < 0:
        fail("invalid --min-time")

    with open(args.velocity, newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames is None:
            fail("velocity.csv empty")
        required_v = [
            "step",
            "time_s",
            "dt_s",
            "max_speed_over_vesc",
            "stage_flags",
            "timestep_flags",
        ]
        for c in required_v:
            if c not in r.fieldnames:
                fail(f"velocity.csv missing column {c}")
        vrows = list(r)
    if not vrows:
        fail("velocity.csv has no rows")

    expected_step = 0
    prev_time = None
    vsteps = set()
    vtimes = {}
    worst_ratio = 0.0
    worst_ratio_step = None
    for row in vrows:
        step = parse_int(row["step"], "step", expected_step)
        if step != expected_step:
            fail(f"velocity step not contiguous: expected {expected_step}, got {step}")
        t = parse_float(row["time_s"], "time_s", step)
        if prev_time is not None and not (t > prev_time):
            fail(f"velocity time not increasing at step {step}: {t} <= {prev_time}")
        prev_time = t
        parse_float(row["dt_s"], "dt_s", step)
        ratio = parse_float(row["max_speed_over_vesc"], "max_speed_over_vesc", step)
        if not 0 <= ratio < RATIO_TOL:
            fail(f"ratio {ratio} >= {RATIO_TOL} at step {step}")
        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_ratio_step = step
        if "stage_flags" in row and row["stage_flags"] not in (None, "", "0", "0.0"):
            fail(f"stage_flags populated at step {step}: {row['stage_flags']!r}")
        if "timestep_flags" in row and row["timestep_flags"] not in (None, "", "0", "0.0"):
            fail(f"timestep_flags populated at step {step}: {row['timestep_flags']!r}")
        vsteps.add(step)
        vtimes[step] = t
        expected_step += 1

    end_time = prev_time
    if end_time < args.min_time:
        fail(f"end time {end_time} < min-time {args.min_time}")

    with open(args.profile, newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames is None:
            fail("profile.csv empty")
        required_p = [
            "step",
            "time_s",
            "layer",
            "selection",
            "count",
            "invalid",
            "pressure_floor_count",
            "invalid_acoustic_count",
            "mass_kg",
            "rho_mean",
            "rho_prem_mean",
            "relative_rho",
            "p_mean",
            "p_prem_mean",
            "relative_p",
            "rho_l1",
            "p_l1",
        ]
        for c in required_p:
            if c not in r.fieldnames:
                fail(f"profile.csv missing column {c}")
        prows = list(r)

    pmap = {}
    psteps = set()
    for row in prows:
        step = parse_int(row["step"], "step", -1)
        if step not in vsteps:
            fail(f"profile step {step} not in velocity steps")
        t = parse_float(row["time_s"], "time_s", step)
        if abs(t - vtimes[step]) > 1e-9 * max(1.0, abs(vtimes[step])):
            fail(f"profile time mismatch at step {step}: {t} vs {vtimes[step]}")
        layer = parse_int(row["layer"], "layer", step)
        sel = row["selection"].strip() if row["selection"] else ""
        if sel not in SELECTIONS:
            fail(f"bad selection {sel!r} at step {step}")
        if layer < -1 or layer >= layers:
            fail(f"bad layer {layer} at step {step}")
        if layer == -1 and sel != "outside":
            fail(f"layer -1 with selection {sel} at step {step}")
        if layer >= 0 and sel == "outside":
            fail(f"layer {layer} with outside at step {step}")
        key = (step, layer, sel)
        if key in pmap:
            fail(f"duplicate profile row {key}")
        pmap[key] = row
        psteps.add(step)

    last_step = expected_step - 1
    if 0 not in psteps:
        fail("profile missing step 0")
    if last_step not in psteps:
        fail(f"profile missing final step {last_step}")
    intermediates = [s for s in psteps if 0 < s < last_step]
    if not intermediates:
        fail("profile missing intermediate step")
    if len(psteps) < 3:
        fail("profile has fewer than 3 distinct steps")

    worst = {
        "rho_l1": (0.0, None, None),
        "p_l1": (0.0, None, None),
        "rel_rho": (0.0, None, None),
        "rel_p": (0.0, None, None),
        "mass_rel": (0.0, None),
        "p_floor": 0,
        "invalid": 0,
        "invalid_acoustic": 0,
    }

    for step in sorted(psteps):
        for layer in range(layers):
            for sel in ("all", "interior_2h"):
                key = (step, layer, sel)
                if key not in pmap:
                    fail(f"missing profile row step={step} layer={layer} sel={sel}")
                row = pmap[key]
                count = parse_int(row["count"], "count", step)
                invalid = parse_int(row["invalid"], "invalid", step)
                pfc = parse_int(row["pressure_floor_count"], "pressure_floor_count", step)
                iac = parse_int(row["invalid_acoustic_count"], "invalid_acoustic_count", step)
                if invalid != 0:
                    worst["invalid"] += 1
                    fail(f"invalid={invalid} at step={step} layer={layer} sel={sel}")
                if pfc != 0:
                    worst["p_floor"] += 1
                    fail(f"pressure_floor_count={pfc} at step={step} layer={layer} sel={sel}")
                if iac != 0:
                    worst["invalid_acoustic"] += 1
                    fail(f"invalid_acoustic_count={iac} at step={step} layer={layer} sel={sel}")
                if count < 0:
                    fail(f"negative count step={step} layer={layer}")
                if count == 0:

                    if sel == "all":
                        fail(f"empty all-layer row step={step} layer={layer}")
                    for c in ("rho_l1", "p_l1"):
                        v = row[c].strip() if row[c] else ""
                        if v and v != "NA":
                            fail(f"populated {c} on empty row step={step} layer={layer} sel={sel}")
                    continue
                rho_l1 = parse_float(row["rho_l1"], "rho_l1", step)
                p_l1 = parse_float(row["p_l1"], "p_l1", step)
                if not 0 <= rho_l1 <= RHO_TOL:
                    fail(f"rho_l1={rho_l1} > {RHO_TOL} step={step} layer={layer} sel={sel}")
                if not 0 <= p_l1 <= P_TOL:
                    fail(f"p_l1={p_l1} > {P_TOL} step={step} layer={layer} sel={sel}")
                if rho_l1 > worst["rho_l1"][0]:
                    worst["rho_l1"] = (rho_l1, step, layer)
                if p_l1 > worst["p_l1"][0]:
                    worst["p_l1"] = (p_l1, step, layer)
                rr = row["relative_rho"].strip() if row["relative_rho"] else ""
                rp = row["relative_p"].strip() if row["relative_p"] else ""
                if rr and rr != "NA":
                    v = parse_float(rr, "relative_rho", step)
                    if abs(v) > worst["rel_rho"][0]:
                        worst["rel_rho"] = (abs(v), step, layer)
                    if abs(v) > RHO_TOL:
                        fail(
                            f"relative_rho={v} exceeds {RHO_TOL} step={step} layer={layer} sel={sel}"
                        )
                if rp and rp != "NA":
                    v = parse_float(rp, "relative_p", step)
                    if abs(v) > worst["rel_p"][0]:
                        worst["rel_p"] = (abs(v), step, layer)
                    if abs(v) > P_TOL:
                        fail(f"relative_p={v} exceeds {P_TOL} step={step} layer={layer} sel={sel}")

        key = (step, -1, "outside")
        if key not in pmap:
            fail(f"missing outside row at step {step}")
        row = pmap[key]
        count = parse_int(row["count"], "count", step)
        if count != 0:
            fail(f"outside count {count} != 0 at step {step}")
        mass = parse_float(row["mass_kg"], "mass_kg", step, allow_na=True)
        if mass is not None and mass != 0.0:
            fail(f"outside mass {mass} != 0 at step {step}")

        if args.check_crust:
            crust = parse_float(pmap[(step, 5, "all")]["mass_kg"], "mass_kg", step)
            error = abs(crust / CRUST_KG - 1)
            max_crust_error = max(max_crust_error, error)
            if error > MASS_TOL:
                fail(f"crust mass relative error {error} > {MASS_TOL} at step {step}")

        total = 0.0
        for layer in range(layers):
            row = pmap[(step, layer, "all")]
            total += parse_float(row["mass_kg"], "mass_kg", step)
        if args.particles is not None:
            count = sum(int(pmap[step, l, "all"]["count"]) for l in range(layers))
            if count != args.particles:
                fail(f"unexpected particle count {count} at step {step}")
        if args.body == "theia":
            core = parse_float(pmap[step, 0, "all"]["mass_kg"], "mass_kg", step)
            if abs(core / (0.30 * reference_mass) - 1) > MASS_TOL:
                fail(f"Theia core mass mismatch at step {step}")
        rel = abs(total - reference_mass) / reference_mass
        if rel > worst["mass_rel"][0]:
            worst["mass_rel"] = (rel, step)
        if rel > MASS_TOL:
            fail(f"total mass relative error {rel} > {MASS_TOL} at step {step}")

    if args.check_crust:
        print(f"PREM crust kg={CRUST_KG:.12g} worst relative error={max_crust_error:.8g}")
    print(f"OK steps={len(vsteps)} profile_steps={len(psteps)} end_time={end_time}")
    print(f"worst ratio={worst_ratio:.6g} at step {worst_ratio_step}")
    print(
        f"worst rho_l1={worst['rho_l1'][0]:.6g} step={worst['rho_l1'][1]} layer={worst['rho_l1'][2]}"
    )
    print(f"worst p_l1={worst['p_l1'][0]:.6g} step={worst['p_l1'][1]} layer={worst['p_l1'][2]}")
    print(
        f"worst rel_rho={worst['rel_rho'][0]:.6g} step={worst['rel_rho'][1]} layer={worst['rel_rho'][2]}"
    )
    print(f"worst rel_p={worst['rel_p'][0]:.6g} step={worst['rel_p'][1]} layer={worst['rel_p'][2]}")
    print(f"worst mass_rel={worst['mass_rel'][0]:.6g} step={worst['mass_rel'][1]}")


if __name__ == "__main__":
    main()
