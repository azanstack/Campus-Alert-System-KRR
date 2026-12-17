import json, os, sys
import pandas as pd, numpy as np
sys.path.insert(0, os.getcwd())
try:
    import campus_alert as ca            # works when campus_alert.py is saved next to this file/notebook
except ModuleNotFoundError:
    # Jupyter fallback: campus_alert.py was pasted into an earlier cell and run, so its
    # functions already live in the notebook's namespace.
    ca = sys.modules["__main__"]
    if not hasattr(ca, "decide"):
        raise SystemExit("Save campus_alert.py in this folder, or run its cell first.")
df,src=ca.load_occupancy(); ev=ca.simulate_access_events(df)
def run(light_t=150, co2_t=700):
    cnt={}; 
    orig=ca.derive_base_facts
    rows=[]
    for _,r in ev.iterrows():
        b,n=orig(r)
        if b["light_on"] is not None: b["light_on"]=r["Light"]>light_t
        if b["co2_high"] is not None: b["co2_high"]=r["CO2"]>co2_t
        res=ca.decide(b,n); rows.append(res["decision"])
    return pd.Series(rows).value_counts().to_dict()
out={"sens":{}}
for lt in (50,100,150,250,350):
    d=run(light_t=lt); out["sens"][f"light>{lt}"]=d
for ct in (500,600,700,900,1100):
    d=run(co2_t=ct); out["sens"][f"co2>{ct}"]=d
# baseline: crisp threshold alarm (after hours AND (light on OR co2 high OR sensor occupied))
bl=0; sysalerts=0; both=0; blonly=0; sysonly=0
for _,r in ev.iterrows():
    b,n=ca.derive_base_facts(r); res=ca.decide(b,n)
    s=res["decision"].startswith("ALERT")
    base=bool(b["after_hours"]) and ((b["light_on"] is True) or (b["co2_high"] is True) or (b["sensor_occupied"] is True) or bool(b["door_forced"]))
    # baseline also alarms on badge-authorised presence
    bl+=base; sysalerts+=s; both+=(base and s); blonly+=(base and not s); sysonly+=(s and not base)
out["base"]=dict(baseline=int(bl),system=int(sysalerts),both=int(both),baseline_only=int(blonly),system_only=int(sysonly))
# authorised after-hours records suppressed
auth=0
for _,r in ev.iterrows():
    b,n=ca.derive_base_facts(r)
    if b["after_hours"] and b["badge_scan"] and (b["sensor_occupied"] or b["light_on"]): auth+=1
out["authorised_after_hours"]=auth
out["after_hours_total"]=int(sum(ca.derive_base_facts(r)[0]["after_hours"] for _,r in ev.iterrows()))
os.makedirs('output', exist_ok=True)
with open('output/experiments.json', 'w', encoding='utf-8') as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
