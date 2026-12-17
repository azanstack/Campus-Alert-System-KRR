"""
Interactive Streamlit Dashboard for KRR-A42
Explainable Campus Safety Alert System
Student: Muhammad Azan Ali (17554)
"""
import os
import json
import pandas as pd
import streamlit as st

import campus_alert as ca

st.set_page_config(
    page_title="KRR-A42 Campus Safety Alert System",
    page_icon="🛡️",
    layout="wide",
)

# ----------------------------------------------------------------- HELPERS
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

def load_json(filename):
    path = os.path.join(OUT_DIR, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None

def decision_badge(decision: str):
    if "HIGH" in decision:
        st.error(f"### 🚨 Decision: {decision}")
    elif "MEDIUM" in decision:
        st.warning(f"### ⚠️ Decision: {decision}")
    elif "LOW" in decision:
        st.info(f"### ℹ️ Decision: {decision}")
    elif "REVIEW" in decision:
        st.warning(f"### 🔍 Decision: {decision}")
    else:
        st.success(f"### ✅ Decision: {decision}")

def parse_tri_state(label: str):
    if label == "True":
        return True
    if label == "False":
        return False
    return None  # UNKNOWN

@st.cache_data
def get_dataset_results():
    df, src = ca.load_occupancy()
    ev = ca.simulate_access_events(df)
    rows = []
    for _, r in ev.iterrows():
        base, notes = ca.derive_base_facts(r)
        res = ca.decide(base, notes)
        rows.append(
            dict(
                date=r["date"],
                zone=r["zone"],
                decision=res["decision"],
                review=res["review"],
                fired=" ".join(res["fired"]),
                notes="; ".join(notes),
            )
        )
    return pd.DataFrame(rows), src, len(df)

# ----------------------------------------------------------------- HEADER
st.title("🛡️ KRR-A42: Explainable Campus Safety Alert System")
st.caption(
    "Rule-based, forward-chaining alert reasoner with **Why**, **Why-Not**, and **Counterfactual** explanations."
)

tab_sim, tab_dash, tab_kb, tab_tests, tab_exp = st.tabs([
    "🎮 Live Simulator",
    "📊 Dataset Dashboard",
    "📜 Knowledge Base",
    "🧪 Test Suite",
    "🔬 Experiments",
])

# ----------------------------------------------------------------- TAB 1: LIVE SIMULATOR
with tab_sim:
    st.subheader("Interactive Alert Reasoner")
    st.write(
        "Adjust raw sensor and access-event facts below (including **UNKNOWN** to simulate missing or faulty sensors) "
        "to see how the forward-chaining engine decides and explains its reasoning."
    )

    col_preset, col_blank = st.columns([2, 3])
    preset_options = ["Custom Input"] + [f"{tid}: {desc}" for tid, desc, _, _ in ca.TESTS]
    chosen_preset = col_preset.selectbox("Load a test scenario preset:", preset_options)

    if chosen_preset != "Custom Input":
        tid = chosen_preset.split(":")[0]
        base_default = next(t[2] for t in ca.TESTS if t[0] == tid)
    else:
        base_default = ca.mk(sensor_occupied=True, light_on=True, after_hours=True)

    def idx_for(val):
        return 0 if val is True else (1 if val is False else 2)

    tri_opts = ["True", "False", "UNKNOWN (None)"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Environmental Sensors**")
        sensor_occupied = parse_tri_state(
            st.selectbox("sensor_occupied", tri_opts, index=idx_for(base_default["sensor_occupied"]))
        )
        light_on = parse_tri_state(
            st.selectbox("light_on (>150 lux)", tri_opts, index=idx_for(base_default["light_on"]))
        )
        co2_high = parse_tri_state(
            st.selectbox("co2_high (>700 ppm)", tri_opts, index=idx_for(base_default["co2_high"]))
        )
        temp_warm = parse_tri_state(
            st.selectbox("temp_warm (>21.5 °C)", tri_opts, index=idx_for(base_default["temp_warm"]))
        )

    with c2:
        st.markdown("**Access & Context (SIMULATED)**")
        after_hours = parse_tri_state(
            st.selectbox("after_hours", tri_opts, index=idx_for(base_default["after_hours"]))
        )
        badge_scan = parse_tri_state(
            st.selectbox("badge_scan", tri_opts, index=idx_for(base_default["badge_scan"]))
        )
        door_forced = parse_tri_state(
            st.selectbox("door_forced", tri_opts, index=idx_for(base_default["door_forced"]))
        )
        restricted_zone = parse_tri_state(
            st.selectbox("restricted_zone", tri_opts, index=idx_for(base_default["restricted_zone"]))
        )

    with c3:
        st.markdown("**Reliability & Health**")
        camera_online = parse_tri_state(
            st.selectbox("camera_online", tri_opts, index=idx_for(base_default["camera_online"]))
        )
        light_unreliable = st.checkbox(
            "light_unreliable", value=bool(light_on is None or base_default["light_unreliable"])
        )
        co2_unreliable = st.checkbox(
            "co2_unreliable", value=bool(co2_high is None or base_default["co2_unreliable"])
        )
        temp_unreliable = st.checkbox(
            "temp_unreliable", value=bool(temp_warm is None or base_default["temp_unreliable"])
        )

    sim_base = dict(
        light_on=light_on,
        co2_high=co2_high,
        temp_warm=temp_warm,
        sensor_occupied=sensor_occupied,
        light_unreliable=light_unreliable,
        co2_unreliable=co2_unreliable,
        temp_unreliable=temp_unreliable,
        after_hours=after_hours,
        badge_scan=badge_scan,
        door_forced=door_forced,
        camera_online=camera_online,
        restricted_zone=restricted_zone,
    )

    res = ca.decide(sim_base)
    st.divider()
    decision_badge(res["decision"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Rules Fired", len(res["fired"]))
    m2.metric("Human Review Flag", "Yes" if res["review"] else "No")
    m3.metric("Blocked Rules (UNKNOWN)", len(res["blocked"]))

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("#### ❓ Why? (Backward Proof Trace)")
        st.code(ca.why(res), language="text")

        st.markdown("#### 🔄 Forward-Chaining Execution Trace")
        if res["trace"]:
            st.code("\n".join(res["trace"]), language="text")
        else:
            st.write("No rules fired.")

    with e2:
        target = st.selectbox(
            "Inspect **Why-Not** & **Counterfactual** for target:",
            ["alert_high", "alert_medium", "alert_low", "unauthorised_presence", "restricted_breach"],
        )
        st.markdown(f"#### 🚫 Why-Not `{target}`?")
        st.code(ca.why_not(res, target=target), language="text")

        st.markdown(f"#### 🔀 Counterfactual (min flips ≤ 2 for `{target}`)")
        if res["facts"].get(target) is True:
            st.success(f"`{target}` is already derived.")
        else:
            cf = ca.counterfactual(sim_base, target=target, max_changes=2)
            if cf:
                st.json(cf)
            else:
                st.write("No 1–2 fact flip makes this target derivable.")

    if res["blocked"]:
        st.markdown("#### ⚠️ Rules Blocked by UNKNOWN Evidence")
        st.json(res["blocked"])

# ----------------------------------------------------------------- TAB 2: DATASET DASHBOARD
with tab_dash:
    st.subheader("Batch Dataset Evaluation")
    decisions_csv = os.path.join(OUT_DIR, "decisions.csv")
    summary_json = load_json("summary.json")

    if os.path.exists(decisions_csv) and summary_json:
        df_res = pd.read_csv(decisions_csv)
        src = summary_json.get("source", "Loaded from output/decisions.csv")
        total_records = summary_json.get("records", len(df_res))
        st.info(f"**Data Source:** {src} | **Campus Access Events:** SIMULATED")
    else:
        with st.spinner("Running reasoner on occupancy dataset..."):
            df_res, src, total_records = get_dataset_results()
        st.info(f"**Data Source:** {src} *(computed live)* | **Campus Access Events:** SIMULATED")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Records", total_records)
    k2.metric("Flagged for Review", f"{int(df_res['review'].sum())} ({df_res['review'].mean()*100:.1f}%)")
    k3.metric("Degraded Evidence", int((df_res["notes"].fillna("") != "").sum()))
    k4.metric("Total Rules", len(ca.RULES))

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Decision Distribution")
        st.bar_chart(df_res["decision"].value_counts())

    with ch2:
        st.markdown("#### Rule Firing Frequency")
        fired_series = pd.Series(" ".join(df_res["fired"].fillna("")).split())
        if not fired_series.empty:
            st.bar_chart(fired_series.value_counts())

    st.markdown("#### Inspect Records")
    f1, f2 = st.columns(2)
    zone_filter = f1.multiselect("Filter by Zone", sorted(df_res["zone"].unique()), default=sorted(df_res["zone"].unique()))
    dec_filter = f2.multiselect("Filter by Decision", sorted(df_res["decision"].unique()), default=sorted(df_res["decision"].unique()))

    filtered = df_res[df_res["zone"].isin(zone_filter) & df_res["decision"].isin(dec_filter)]
    st.dataframe(filtered.head(500), use_container_width=True)

# ----------------------------------------------------------------- TAB 3: KNOWLEDGE BASE
with tab_kb:
    st.subheader(f"Rule Base ({len(ca.RULES)} Horn Rules)")
    kb_rows = [
        {
            "Rule ID": r.rid,
            "Priority": r.priority,
            "Name": r.name,
            "Conditions (IF)": " AND ".join(("" if v else "NOT ") + k for k, v in r.cond),
            "Conclusion (THEN)": r.concl,
        }
        for r in ca.RULES
    ]
    st.dataframe(pd.DataFrame(kb_rows), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------- TAB 4: TEST SUITE
with tab_tests:
    st.subheader("Automated Unit Test Cases (T01–T14)")
    test_rows = []
    passed_count = 0
    for tid, desc, base, expected in ca.TESTS:
        r = ca.decide(base)
        ok = r["decision"] == expected
        passed_count += int(ok)
        test_rows.append({
            "ID": tid,
            "Description": desc,
            "Expected": expected,
            "Got": r["decision"],
            "Status": "PASS" if ok else "FAIL",
            "Rules Fired": ", ".join(r["fired"]),
        })

    st.metric("Tests Passed", f"{passed_count} / {len(ca.TESTS)}")
    st.dataframe(pd.DataFrame(test_rows), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------- TAB 5: EXPERIMENTS
with tab_exp:
    st.subheader("Sensitivity & Baseline Comparison")
    exp_data = load_json("experiments.json")
    if not exp_data:
        st.warning("`output/experiments.json` not found. Run `python experiments.py` to populate this tab.")
    else:
        b = exp_data.get("base", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseline Alarms", b.get("baseline", 0))
        c2.metric("KRR System Alerts", b.get("system", 0))
        c3.metric("Both Flagged", b.get("both", 0))
        c4.metric(
            "Authorised After-Hours Suppressed",
            exp_data.get("authorised_after_hours", 0),
            help=f"Out of {exp_data.get('after_hours_total', 0)} after-hours records.",
        )

        st.markdown("#### Threshold Sensitivity Analysis")
        sens = exp_data.get("sens", {})
        if sens:
            sens_df = pd.DataFrame(sens).T.fillna(0).astype(int)
            light_df = sens_df[sens_df.index.str.startswith("light>")]
            co2_df = sens_df[sens_df.index.str.startswith("co2>")]

            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("**Light Threshold Sweep**")
                st.dataframe(light_df, use_container_width=True)
            with sc2:
                st.markdown("**CO2 Threshold Sweep**")
                st.dataframe(co2_df, use_container_width=True)