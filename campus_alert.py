"""
KRR-A42  Explainable Campus Safety Alert System
Student: Muhammad Azan Ali (17554)

Rule-based, explainable alert reasoner.
 - Occupancy sensor data: UCI Occupancy Detection (datatraining.txt / datatest.txt / datatest2.txt)
   placed in ./data/.  If absent, a clearly LABELLED SYNTHETIC stand-in with the same schema is generated.
 - Campus access events: SIMULATED (always labelled as such).
"""
import os, json, random, itertools
from dataclasses import dataclass
import pandas as pd
import numpy as np

try:
    HERE = os.path.dirname(os.path.abspath(__file__))   # normal "python campus_alert.py" run
except NameError:
    HERE = os.getcwd()                                   # Jupyter / interactive: use the notebook folder
DATA = os.path.join(HERE, "data")

# ----------------------------------------------------------------- 1. DATA
def load_occupancy():
    """Return (DataFrame, source_label)."""
    for name in ("datatest.txt", "datatest2.txt", "datatraining.txt"):
        p = os.path.join(DATA, name)
        if os.path.exists(p):
            # UCI files have a header without a name for the leading row-number column,
            # so pandas uses that column as the index; drop it.
            df = pd.read_csv(p).reset_index(drop=True)
            df.columns = [c.strip('"') for c in df.columns]
            need = {"date", "Temperature", "Humidity", "Light", "CO2", "Occupancy"}
            if not need <= set(df.columns):
                raise ValueError(f"{name} is missing columns {sorted(need - set(df.columns))}")
            df["date"] = pd.to_datetime(df["date"])
            return df, "REAL UCI Occupancy Detection (" + name + ")"
    return synth_occupancy(), "SYNTHETIC STAND-IN (same schema as UCI Occupancy Detection)"

def synth_occupancy(n=2665, seed=17554):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2015-02-02 14:19:00", periods=n, freq="min")
    hour = t.hour.values
    occ = ((hour >= 8) & (hour < 18) & (t.dayofweek.values < 5)).astype(int)
    light = np.where(occ == 1, rng.normal(450, 80, n), rng.normal(5, 10, n)).clip(0)
    co2 = np.where(occ == 1, rng.normal(800, 150, n), rng.normal(450, 30, n)).clip(350)
    temp = rng.normal(21 + 0.8 * occ, 0.6, n)
    hum = rng.normal(27, 2, n).clip(15, 40)
    hr = (0.0042 + 0.00001 * (co2 - 400)).round(6)
    df = pd.DataFrame({"date": t, "Temperature": temp.round(2), "Humidity": hum.round(2),
                       "Light": light.round(1), "CO2": co2.round(1),
                       "HumidityRatio": hr, "Occupancy": occ})
    # inject missing / faulty readings so reliability rules are exercised
    for col, frac in (("CO2", .02), ("Light", .02), ("Temperature", .01)):
        idx = rng.choice(n, int(n * frac), replace=False); df.loc[idx, col] = np.nan
    idx = rng.choice(n, 15, replace=False); df.loc[idx, "CO2"] = 9999.0   # stuck/implausible
    return df

def simulate_access_events(df, seed=17554):
    """SIMULATED campus access events (door badge scans, forced door, camera). Labelled SIMULATED."""
    rng = random.Random(seed)
    zones = ["Lab-A", "Library", "Server-Room", "Admin-Block"]
    ev = []
    for i, r in df.iterrows():
        badge = rng.random() < (0.85 if r.Occupancy == 1 else 0.05)
        door = rng.random() < (0.02 if r.Occupancy == 1 else 0.01)
        ev.append(dict(zone=rng.choice(zones), badge_scan=int(badge), door_forced=int(door),
                       camera_online=int(rng.random() > 0.05), source="SIMULATED"))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(ev)], axis=1)

# ------------------------------------------------- 2. KNOWLEDGE REPRESENTATION
# A fact is (name -> True/False/None). None = UNKNOWN (missing or unreliable evidence).
RANGES = {"Temperature": (5, 45), "Humidity": (0, 100), "Light": (0, 3000), "CO2": (300, 5000)}

def derive_base_facts(row, after_hours=None, restricted=None):
    """Turn a raw record into symbolic facts. Unreliable sensors yield UNKNOWN (None) + a reliability fact."""
    f, notes = {}, []
    def val(col):
        v = row.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)): notes.append(f"{col} missing"); return None
        lo, hi = RANGES[col]
        if not (lo <= v <= hi): notes.append(f"{col}={v} outside plausible range [{lo},{hi}]"); return None
        return v
    L, C, T = val("Light"), val("CO2"), val("Temperature")
    f["light_on"]        = None if L is None else bool(L > 150)   # bool(): avoid numpy.bool_
    f["co2_high"]        = None if C is None else bool(C > 700)
    f["temp_warm"]       = None if T is None else bool(T > 21.5)
    f["sensor_occupied"] = bool(int(row["Occupancy"]) == 1) if "Occupancy" in row and not pd.isna(row["Occupancy"]) else None
    f["light_unreliable"] = L is None
    f["co2_unreliable"]   = C is None
    f["temp_unreliable"]  = T is None
    hour = pd.Timestamp(row["date"]).hour; dow = pd.Timestamp(row["date"]).dayofweek
    f["after_hours"]     = bool((hour < 7 or hour >= 19) or dow >= 5) if after_hours is None else after_hours
    f["badge_scan"]      = bool(row.get("badge_scan", 0)) if "badge_scan" in row else None
    f["door_forced"]     = bool(row.get("door_forced", 0)) if "door_forced" in row else None
    f["camera_online"]   = bool(row.get("camera_online", 1)) if "camera_online" in row else None
    f["restricted_zone"] = bool(row.get("zone") in ("Server-Room", "Admin-Block")) if restricted is None else restricted
    return f, notes

@dataclass
class Rule:
    rid: str; name: str
    cond: list            # list of (fact, expected_bool); all must hold (Horn body)
    concl: str            # derived fact (Horn head)
    priority: int = 5     # higher fires first in conflict resolution
    text: str = ""
    def render(self):
        body = " AND ".join(("" if v else "NOT ") + k for k, v in self.cond)
        return f"{self.rid} [p{self.priority}] IF {body} THEN {self.concl}"

RULES = [
 Rule("R01","Presence confirmed",[("sensor_occupied",True),("light_on",True)],"presence_confirmed",5),
 Rule("R02","Presence by CO2",[("sensor_occupied",True),("co2_high",True)],"presence_confirmed",5),
 Rule("R03","Presence by badge",[("badge_scan",True)],"presence_confirmed",6),
 Rule("R04","Room empty",[("sensor_occupied",False),("light_on",False),("badge_scan",False)],"room_empty",5),
 Rule("R05","Unexpected activity",[("presence_confirmed",True),("after_hours",True),("badge_scan",False)],"unauthorised_presence",8),
 Rule("R06","Forced door",[("door_forced",True)],"intrusion_suspected",9),
 Rule("R07","Forced door + empty room",[("door_forced",True),("room_empty",True)],"intrusion_suspected",9),
 Rule("R08","Restricted-zone presence",[("presence_confirmed",True),("restricted_zone",True),("after_hours",True)],"restricted_breach",9),
 Rule("R09","Lights on in empty room",[("light_on",True),("sensor_occupied",False)],"energy_anomaly",2),
 Rule("R10","Sensor conflict",[("sensor_occupied",True),("light_on",False),("co2_high",False)],"sensor_conflict",4),
 Rule("R11","Unreliable CO2",[("co2_unreliable",True)],"evidence_degraded",3),
 Rule("R12","Unreliable light",[("light_unreliable",True)],"evidence_degraded",3),
 Rule("R13","Camera offline",[("camera_online",False)],"evidence_degraded",3),
 Rule("R14","ALERT: high",[("restricted_breach",True)],"alert_high",10),
 Rule("R15","ALERT: high (intrusion)",[("intrusion_suspected",True),("after_hours",True)],"alert_high",10),
 Rule("R16","ALERT: medium",[("unauthorised_presence",True)],"alert_medium",7),
 Rule("R17","ALERT: medium (intrusion in hours)",[("intrusion_suspected",True),("after_hours",False)],"alert_medium",7),
 Rule("R18","ALERT: low (energy)",[("energy_anomaly",True)],"alert_low",2),
 Rule("R19","Review: conflict",[("sensor_conflict",True)],"needs_review",4),
 Rule("R20","Review: degraded evidence + alert",[("evidence_degraded",True),("alert_medium",True)],"needs_review",4),
 Rule("R21","Review: degraded evidence + high",[("evidence_degraded",True),("alert_high",True)],"needs_review",4),
]
RULEMAP = {r.rid: r for r in RULES}
ALERT_LEVELS = ["alert_high", "alert_medium", "alert_low"]

# ---------------------------------------------------------- 3. INFERENCE
BASE_NAMES = {"light_on","co2_high","temp_warm","sensor_occupied","light_unreliable","co2_unreliable",
              "temp_unreliable","after_hours","badge_scan","door_forced","camera_online","restricted_zone"}
def holds(facts, name, expected):
    v = facts.get(name)
    if v is None:
        if name in BASE_NAMES and name in facts: return None   # raw evidence UNKNOWN
        v = False                                              # derived fact not (yet) derived: closed world
    return v == expected

def forward_chain(base):
    """Forward chaining with priority-based conflict resolution and refraction (a rule fires once)."""
    facts = dict(base); fired, trace, unknown_blocks = [], [], {}
    while True:
        agenda = []
        for r in RULES:
            if r.rid in fired: continue
            res = [holds(facts, k, v) for k, v in r.cond]
            if all(x is True for x in res) and facts.get(r.concl) is not True:
                agenda.append(r)
            elif (r.rid not in unknown_blocks and facts.get(r.concl) is not True
                  and not any(x is False for x in res)
                  and any(k in base and base[k] is None for k, v in r.cond)):
                # blocked only by genuinely UNKNOWN raw evidence (derived facts use closed-world: not derived = false)
                unknown_blocks[r.rid] = [k for k, v in r.cond if k in base and base[k] is None]
        if not agenda: break
        agenda.sort(key=lambda r: (-r.priority, r.rid))
        r = agenda[0]
        facts[r.concl] = True; fired.append(r.rid)
        trace.append(f"fire {r.rid}: {r.name} -> {r.concl}")
    # prune: a rule is only 'blocked' if its conclusion was never reached by another route
    unknown_blocks = {rid: u for rid, u in unknown_blocks.items() if facts.get(RULEMAP[rid].concl) is not True}
    return facts, fired, trace, unknown_blocks

def decide(base, notes=()):
    facts, fired, trace, unk = forward_chain(base)
    level = next((a for a in ALERT_LEVELS if facts.get(a) is True), None)
    review = facts.get("needs_review") is True
    # a blocked rule (unknown premise) that could have produced a higher alert forces review
    potential = [rid for rid, u in unk.items() if RULEMAP[rid].concl in ALERT_LEVELS + ["restricted_breach", "intrusion_suspected", "unauthorised_presence", "presence_confirmed"]]
    if potential and not review:
        review = True; trace.append(f"review forced: rules {potential} blocked by UNKNOWN evidence")
    decision = {"alert_high":"ALERT-HIGH","alert_medium":"ALERT-MEDIUM","alert_low":"ALERT-LOW"}.get(level, "NO-ALERT")
    if review and decision == "NO-ALERT" and potential: decision = "NO-ALERT (REVIEW)"
    elif review: decision += " (REVIEW)"
    return dict(decision=decision, facts=facts, fired=fired, trace=trace, blocked=unk, notes=list(notes), review=review)

# ------------------------------------------------------- 4. EXPLANATION
def why(res):
    """Why was the alert raised? Backward trace from the top alert fact to base facts."""
    top = next((a for a in ALERT_LEVELS if res["facts"].get(a) is True), None)
    if not top: return "No alert rule fired."
    lines, seen = [], set()
    def support(fact, depth=0):
        for rid in res["fired"]:
            r = RULEMAP[rid]
            if r.concl == fact and rid not in seen:
                seen.add(rid)
                lines.append("  " * depth + f"{fact} because {r.rid} ({r.name}): " + ", ".join(("" if v else "NOT ") + k for k, v in r.cond))
                for k, v in r.cond: support(k, depth + 1)
    support(top)
    return "\n".join(lines)

def why_not(res, target="alert_high"):
    """Why was `target` NOT concluded? For each rule concluding it list the failing / unknown premises."""
    if res["facts"].get(target) is True: return f"{target} WAS concluded."
    out = []
    for r in RULES:
        if r.concl != target: continue
        parts = []
        for k, v in r.cond:
            x = holds(res["facts"], k, v)
            parts.append(f"{k}={'UNKNOWN' if x is None else bool(res['facts'].get(k))} (needs {v}) -> {'ok' if x else 'UNKNOWN' if x is None else 'FAILS'}")
        out.append(f"{r.rid} not applicable: " + "; ".join(parts))
    return "\n".join(out) if out else "no rule concludes it"

def counterfactual(base, target="alert_high", max_changes=2):
    """Smallest set of base-fact flips (<= max_changes) that makes `target` derivable."""
    keys = [k for k in base if k in BASE_NAMES and k not in ("light_unreliable", "co2_unreliable", "temp_unreliable")]
    for n in range(1, max_changes + 1):
        for combo in itertools.combinations(keys, n):
            b = dict(base)
            for k in combo: b[k] = not bool(b[k]) if b[k] is not None else True
            if forward_chain(b)[0].get(target) is True:
                return {k: b[k] for k in combo}
    return None

# ------------------------------------------------------------ 5. TESTS
def mk(**kw):
    base = dict(light_on=False, co2_high=False, temp_warm=False, sensor_occupied=False, light_unreliable=False,
                co2_unreliable=False, temp_unreliable=False, after_hours=False, badge_scan=False,
                door_forced=False, camera_online=True, restricted_zone=False)
    base.update(kw); return base

TESTS = [
 ("T01","Normal daytime class, badge scan",            mk(sensor_occupied=True,light_on=True,co2_high=True,badge_scan=True), "NO-ALERT"),
 ("T02","Empty room at night, all quiet",              mk(after_hours=True), "NO-ALERT"),
 ("T03","Presence after hours, no badge",              mk(sensor_occupied=True,light_on=True,after_hours=True), "ALERT-MEDIUM"),
 ("T04","Restricted zone presence after hours",        mk(sensor_occupied=True,light_on=True,after_hours=True,restricted_zone=True), "ALERT-HIGH"),
 ("T05","Forced door at night",                        mk(door_forced=True,after_hours=True), "ALERT-HIGH"),
 ("T06","Forced door during hours",                    mk(door_forced=True), "ALERT-MEDIUM"),
 ("T07","Lights left on in empty room",                mk(light_on=True), "ALERT-LOW"),
 ("T08","CO2 sensor unreliable, presence after hours", mk(sensor_occupied=True,light_on=True,co2_high=None,co2_unreliable=True,after_hours=True), "ALERT-MEDIUM (REVIEW)"),
 ("T09","Light AND CO2 unknown, sensor says occupied", mk(sensor_occupied=True,light_on=None,co2_high=None,light_unreliable=True,co2_unreliable=True,after_hours=True), "NO-ALERT (REVIEW)"),
 ("T10","Sensor conflict (occupied, dark, low CO2)",   mk(sensor_occupied=True), "NO-ALERT (REVIEW)"),
 ("T11","Camera offline + restricted breach",          mk(sensor_occupied=True,light_on=True,after_hours=True,restricted_zone=True,camera_online=False), "ALERT-HIGH (REVIEW)"),
 ("T12","Badge scan overrides unauthorised rule",      mk(sensor_occupied=True,light_on=True,after_hours=True,badge_scan=True), "NO-ALERT"),
 ("T13","Forced door, restricted, night, camera off",  mk(door_forced=True,after_hours=True,restricted_zone=True,camera_online=False), "ALERT-HIGH (REVIEW)"),
 ("T14","Unknown badge feed, presence after hours",    mk(sensor_occupied=True,light_on=True,after_hours=True,badge_scan=None), "NO-ALERT (REVIEW)"),
]

def run_tests(log):
    ok = 0
    for tid, desc, base, expected in TESTS:
        res = decide(base); passed = res["decision"] == expected; ok += passed
        log(f"{tid} {desc}\n    expected={expected}  got={res['decision']}  -> {'PASS' if passed else 'FAIL'}\n    fired={res['fired']}")
    log(f"\nSUMMARY: {ok}/{len(TESTS)} tests passed"); return ok

# ------------------------------------------------------------ 6. MAIN
def main():
    out = []
    def log(s=""): print(s); out.append(s)
    df, src = load_occupancy()
    log(f"DATA SOURCE : {src}\nRECORDS     : {len(df)}\nSIMULATED   : door/badge/camera/zone columns are SIMULATED\n")
    log("=== KNOWLEDGE BASE ===")
    for r in RULES: log(r.render())
    log(f"\nTotal rules: {len(RULES)}\n\n=== TEST CASES ===")
    ok = run_tests(log)

    log("\n=== EXPLANATION DEMOS ===")
    for tid in ("T04", "T03", "T08", "T07"):
        t = next(x for x in TESTS if x[0] == tid); res = decide(t[2])
        log(f"\n[{tid}] {t[1]} -> {res['decision']}\nWHY:\n{why(res)}")
    t = next(x for x in TESTS if x[0] == "T03"); res = decide(t[2])
    log(f"\nWHY-NOT alert_high for T03:\n{why_not(res)}")
    log(f"COUNTERFACTUAL for T03 (to reach alert_high): {counterfactual(t[2])}")
    t = next(x for x in TESTS if x[0] == "T02"); res = decide(t[2])
    log(f"COUNTERFACTUAL for T02 (to reach alert_high): {counterfactual(t[2])}")

    log("\n=== DATASET RUN ===")
    ev = simulate_access_events(df)
    rows, stats = [], {}
    for _, r in ev.iterrows():
        base, notes = derive_base_facts(r); res = decide(base, notes)
        rows.append(dict(date=r["date"], zone=r["zone"], decision=res["decision"], review=res["review"],
                         fired=" ".join(res["fired"]), notes="; ".join(notes)))
    R = pd.DataFrame(rows)
    log("Decision distribution:\n" + R["decision"].value_counts().to_string())
    log(f"\nRecords flagged for human review: {int(R.review.sum())} ({R.review.mean()*100:.1f}%)")
    log(f"Records with unreliable/missing evidence: {int((R.notes!='').sum())}")
    log("Rule firing frequency:\n" + pd.Series(" ".join(R.fired).split()).value_counts().to_string())
    os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
    R.to_csv(os.path.join(HERE, "output", "decisions.csv"), index=False)
    with open(os.path.join(HERE, "output", "run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    summary = dict(source=src, records=len(df), rules=len(RULES), tests=len(TESTS), passed=ok,
                   dist=R.decision.value_counts().to_dict(), review=int(R.review.sum()),
                   degraded=int((R.notes != "").sum()),
                   fire=pd.Series(" ".join(R.fired).split()).value_counts().to_dict())
    with open(os.path.join(HERE, "output", "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)

if __name__ == "__main__":
    main()
