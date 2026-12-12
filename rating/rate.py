"""Blind rating tool for the CS-411 p-value study (Team Big ROM).

Run:  streamlit run rate.py   (from this folder)
Needs completes.csv next to this file: Google Sheet > "completes" tab >
File > Download > Comma-separated values (.csv), renamed to completes.csv.

Each rater types their name; ratings go to ratings_<name>.csv in this folder.
Raters never see the condition, the participant code or the AI chats.
"""
import csv
import glob
import hashlib
import os
import random
from datetime import datetime

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "completes.csv")
SEED = 411

# ---------------------------------------------------------------- texts
# Exact test texts, copied from prototype.py (TEST_FORMS, POST_ONLY).
FORMS = {
    "A": {
        "scenario": "A company tests a new **button** on its website. Visitors "
                    "who see the new button click it more often than visitors "
                    "who see the old one. The test gives **p = 0.03**.",
        "q1": "What does this p-value mean?",
        "q2": ["The probability that the new button has no effect (H₀ is "
               "true) is 3%.",
               "The probability that the difference in clicks is due to "
               "chance is 3%.",
               "If the new button had no effect (H₀ true), a difference in "
               "clicks at least this large would occur about 3% of the time.",
               "There is a 97% probability that the new button really gets "
               "more clicks (H₁ is true)."],
        "q3": "The company repeats the test twice. One replication gives "
              "**p = 0.038**, the other gives **p = 0.062**. How different is "
              "the evidence from these two replications? *(rating from "
              "1 = almost the same evidence to 5 = completely different "
              "evidence, then \"Explain your rating\")*",
        "q4": "A colleague runs another test and gets **p = 0.08**. They "
              "conclude: *\"p = 0.08, so the new button has no effect.\"* "
              "Evaluate this claim.",
    },
    "B": {
        "scenario": "Students using a **new study method** score higher on an "
                    "exam than students who do not use it. The test gives "
                    "**p = 0.02**.",
        "q1": "What does this p-value mean?",
        "q2": ["The probability that the study method has no effect (H₀ is "
               "true) is 2%.",
               "The probability that the difference in scores is due to "
               "chance is 2%.",
               "If the study method had no effect (H₀ true), a difference in "
               "scores at least this large would occur about 2% of the time.",
               "There is a 98% probability that the study method really "
               "improves scores (H₁ is true)."],
        "q3": "The study is repeated twice. One replication gives "
              "**p = 0.042**, the other gives **p = 0.058**. How different is "
              "the evidence from these two replications? *(rating from "
              "1 = almost the same evidence to 5 = completely different "
              "evidence, then \"Explain your rating\")*",
        "q4": "Another group runs the study and gets **p = 0.09**. They "
              "conclude: *\"p = 0.09, so the method does not work.\"* "
              "Evaluate this claim.",
    },
}
Q5 = ("A news headline says: *\"Study proves green tea lowers stress: only a "
      "4% chance the result is a fluke (p = 0.04).\"* What, if anything, is "
      "wrong with this headline?")

# What a full-mark (2) answer looks like, per question and form.
IDEAL = {
    ("q1", "A"): "If the new button had no effect (H₀ true), a difference in "
                 "clicks at least this large would occur about 3% of the "
                 "time.",
    ("q1", "B"): "If the study method had no effect (H₀ true), a difference "
                 "in scores at least this large would occur about 2% of the "
                 "time.",
    ("q3", "A"): "Rating 1–2: almost the same evidence. 0.038 and 0.062 are "
                 "very close; they only fall on opposite sides of 0.05, which "
                 "is a convention, not a sharp line.",
    ("q3", "B"): "Rating 1–2: almost the same evidence. 0.042 and 0.058 are "
                 "very close; they only fall on opposite sides of 0.05, which "
                 "is a convention, not a sharp line.",
    ("q4", "A"): "The claim is wrong. p = 0.08 means we fail to reject H₀ at "
                 "α = 0.05, i.e. the evidence is not strong enough. That does "
                 "not show the button has no effect (absence of evidence is "
                 "not evidence of absence; the test may be too small).",
    ("q4", "B"): "The claim is wrong. p = 0.09 means we fail to reject H₀ at "
                 "α = 0.05, i.e. the evidence is not strong enough. That does "
                 "not show the method does not work (absence of evidence is "
                 "not evidence of absence; the study may be too small).",
    ("q5", ""): "p = 0.04 is not the chance that the result is a fluke: it "
                "means that if green tea had no effect, a result at least "
                "this extreme would occur about 4% of the time. (Bonus: one "
                "study with p = 0.04 does not \"prove\" anything.)",
}

RUBRICS = {
    "q1": {2: "Conditions on H₀ (\"if H₀ is true / no effect\") **and** refers "
              "to data at least as extreme, without giving a probability to "
              "H₀ or H₁.",
           1: "Only one of the two (condition on H₀ **or** \"at least as "
              "extreme\").",
           0: "Gives a probability to H₀/H₁ or to \"chance/fluke\", or no "
              "answer."},
    "q3": {2: "Rates the evidence as similar (1–2) **and** justifies it by the "
              "closeness of the p-values or the arbitrariness of 0.05.",
           1: "Rates it as similar (1–2) without a valid justification.",
           0: "Treats the results as different findings because they fall on "
              "either side of 0.05 (or rating 3–5 with that reasoning)."},
    "q4": {2: "Rejects the claim **and** explains that not rejecting H₀ does "
              "not show there is no effect.",
           1: "Rejects the claim without a valid reason.",
           0: "Accepts the claim, or no answer."},
}
RUBRICS["q5"] = {
    2: "Identifies that p is **not** the chance of a fluke **and** gives the "
       "correct reading (if no effect / H₀ true, data at least this extreme "
       "4% of the time). \"Proves\" being too strong is a plus, not required.",
    1: "Says the headline misreads p (or that \"proves\" is too strong) but "
       "without the correct reading.",
    0: "Accepts the headline, repeats the fluke reading, or no answer."}

F_PROMPTS = {
    "F1": {"context": "Coin flipped 100 times, 60 heads. H₀: fair coin, "
                      "two-sided. Z = 2, p ≈ 0.046.",
           "question": "In your own words, what does this p-value tell us?",
           "model": "If the coin were fair, we would see a result at least as "
                    "extreme as 60 heads (60 or more, or 40 or fewer) in about "
                    "4.6% of experiments of 100 flips. … It does not tell us "
                    "the probability that the coin is fair.",
           "labels": ["P_H0", "CHANCE", "ONE_MINUS_P", "NO_CONDITION",
                      "NO_EXTREME"]},
    "F2": {"context": "Coffee machine should pour 250 ml; x̄ = 244 ml, SE = 2, "
                      "Z = −3. H₀: μ = 250, H₁: μ < 250. p ≈ 0.00135.",
           "question": "What does p ≈ 0.00135 mean for the coffee machine?",
           "model": "If the machine really poured 250 ml on average, a sample "
                    "mean of 244 ml or lower would happen only about 0.135% "
                    "of the time. … It is not the probability that the "
                    "machine works correctly.",
           "labels": ["P_H0", "CHANCE", "ONE_MINUS_P", "NO_CONDITION",
                      "NO_EXTREME"]},
    "F3": {"context": "Coin, two-sided, α = 0.05. 60 heads → p ≈ 0.046 "
                      "(reject); 59 heads → p ≈ 0.072 (fail to reject).",
           "question": "Are these really different findings? Why?",
           "model": "Not really. The decisions differ, but the evidence is "
                    "very similar: one extra head moves p only a little. "
                    "α = 0.05 is a convention. 60 heads does not prove the "
                    "coin is biased, and 59 heads does not prove it is fair.",
           "labels": ["HARD_THRESHOLD", "PROVES_H0"]},
}
CODE_HELP = {
    "CORRECT": "fully correct for this prompt",
    "P_H0": "p = probability that H₀ is true",
    "CHANCE": "p = probability the result is a fluke / due to chance",
    "ONE_MINUS_P": "1 − p = probability that H₁ is true",
    "NO_CONDITION": "right idea but forgets \"if H₀ is true\"",
    "NO_EXTREME": "right idea but forgets \"or more extreme\" (exactly this "
                  "result)",
    "HARD_THRESHOLD": "treats 0.046 vs 0.072 as different findings",
    "PROVES_H0": "says failing to reject proves H₀ (coin is fair)",
    "OTHER_ERROR": "another mistake not on the list",
    "NO_ANSWER": "blank, \"idk\", or not an attempt",
}
FLAGS = ["Revision answers the tutor/follow-up, not the prompt",
         "Revision is (near) copy of the model answer"]
O_QUESTIONS = {
    "o1": "What, if anything, helped you understand what a p-value means?",
    "o2": "Where, if anywhere, did you get stuck? What did you do next?",
    "o3": "When you revised one of your answers, what made you change it "
          "(or keep it)?",
}


# ---------------------------------------------------------------- data
def item_id(pid, field):
    return hashlib.sha1(f"{pid}|{field}".encode()).hexdigest()[:6]


@st.cache_data
def load_items(mtime):
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    df = df[df["participant_id"].str.match(r"^P\d+$")]
    df = df.drop_duplicates("participant_id", keep="last")
    tests, frees, opens = [], [], []
    for _, r in df.iterrows():
        pid = r["participant_id"]
        for phase in ("pre", "post"):
            form = r.get(f"{phase}_form", "")
            for q in ("q1", "q3", "q4"):
                answer = r.get(f"{phase}_{q}", "")
                if q == "q3":
                    answer = (f"**Rating:** {r.get(f'{phase}_q3_rating', '')}"
                              f"\n\n**Why:** {r.get(f'{phase}_q3_why', '')}")
                tests.append(dict(id=item_id(pid, f"{phase}_{q}"), pid=pid,
                                  field=f"{phase}_{q}", q=q, form=form,
                                  answer=answer))
        tests.append(dict(id=item_id(pid, "post_q5"), pid=pid,
                          field="post_q5", q="q5", form="",
                          answer=r.get("post_q5", "")))
        for f in ("F1", "F2", "F3"):
            frees.append(dict(id=item_id(pid, f), pid=pid, field=f,
                              first=r.get(f"{f}_first", ""),
                              revised=r.get(f"{f}_revised", "")))
        for o in O_QUESTIONS:
            opens.append(dict(id=item_id(pid, o), pid=pid, field=o,
                              answer=r.get(f"post_{o}", "")))
    rng = random.Random(SEED)
    rng.shuffle(tests)
    rng.shuffle(frees)
    rng.shuffle(opens)
    return tests, frees, opens, len(df)


def ratings_path(rater):
    safe = "".join(c for c in rater.lower() if c.isalnum()) or "anon"
    return os.path.join(HERE, f"ratings_{safe}.csv")


COLUMNS = ["rater", "item_id", "pid", "field", "score", "codes_first",
           "codes_revised", "flags", "note", "saved_at"]


def load_ratings(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["item_id"]: row for row in csv.DictReader(f)}


def save_rating(path, row):
    ratings = load_ratings(path)
    row["saved_at"] = datetime.now().isoformat(timespec="seconds")
    ratings[row["item_id"]] = row
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(ratings.values())


# ---------------------------------------------------------------- ui
st.set_page_config(page_title="Blind rating", layout="wide")
st.title("Blind rating: p-value study")

if not os.path.exists(DATA):
    st.error(f"Put the exported **completes.csv** in `{HERE}` and reload.")
    st.stop()

tests, frees, opens, n_people = load_items(os.path.getmtime(DATA))
rater = st.sidebar.text_input("Your name (rater)").strip()
if not rater:
    st.info("Type your name in the sidebar to start. Your ratings are saved "
            "to your own file, so two raters never see each other's scores.")
    st.stop()
path = ratings_path(rater)
done = load_ratings(path)
st.sidebar.caption(f"{n_people} participants · saving to "
                   f"`{os.path.basename(path)}`")


def navigator(items, key):
    """Pick the item to show: first unrated by default, or by number."""
    n_done = sum(i["id"] in done for i in items)
    st.progress(n_done / len(items) if items else 1.0,
                text=f"{n_done} / {len(items)} rated")
    pos_key = f"pos_{key}"
    if pos_key not in st.session_state:
        st.session_state[pos_key] = next(
            (k for k, i in enumerate(items) if i["id"] not in done), 0)
    c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
    if c1.button("← Previous", key=f"prev_{key}"):
        st.session_state[pos_key] = max(0, st.session_state[pos_key] - 1)
    if c2.button("Next →", key=f"next_{key}"):
        st.session_state[pos_key] = min(len(items) - 1,
                                        st.session_state[pos_key] + 1)
    if c3.button("Next unrated", key=f"unrated_{key}"):
        st.session_state[pos_key] = next(
            (k for k, i in enumerate(items) if i["id"] not in done),
            st.session_state[pos_key])
    pos = c4.number_input("Item #", 1, len(items),
                          st.session_state[pos_key] + 1, key=f"num_{key}_"
                          f"{st.session_state[pos_key]}") - 1
    st.session_state[pos_key] = pos
    item = items[pos]
    status = "✅ rated" if item["id"] in done else "⬜ not rated yet"
    st.caption(f"Item {pos + 1} · id `{item['id']}` · {status}")
    return item, done.get(item["id"], {})


def advance(key, items):
    st.session_state[f"pos_{key}"] = min(len(items) - 1,
                                         st.session_state[f"pos_{key}"] + 1)


tab_t, tab_f, tab_o, tab_a = st.tabs(
    ["Tests Q1/Q3/Q4/Q5 (RQ1)", "F1–F3 first vs revised (RQ2)",
     "O1–O3 themes", "Agreement"])

with tab_t:
    item, prev = navigator(tests, "t")
    q = item["q"]
    left, right = st.columns([3, 2])
    with left:
        if q == "q5":
            st.markdown("##### The participant saw this question "
                        "(end of the post-test only)")
            with st.container(border=True):
                st.markdown("**👉 Question 5: YOU ARE GRADING THIS**")
                st.markdown(Q5)
        else:
            form = FORMS.get(item["form"], FORMS["A"])
            st.markdown("##### The participant saw this whole test page")
            st.caption("All four questions share the scenario below. Only the "
                       "highlighted one is graded here.")
            st.markdown(f"**Scenario.** {form['scenario']}")
            for n, key in enumerate(("q1", "q2", "q3", "q4"), 1):
                if key == q:
                    with st.container(border=True):
                        st.markdown(f"**👉 Question {n}: YOU ARE GRADING "
                                    f"THIS**")
                        st.markdown(form[key])
                elif key == "q2":
                    st.caption(f"Question {n} (true/false, auto-scored): "
                               + " / ".join(f"({i + 1}) {t}" for i, t in
                                            enumerate(form["q2"])))
                else:
                    st.caption(f"Question {n}: {form[key]}")
        st.markdown("##### Participant's answer")
        st.info(item["answer"].strip() or "*(empty)*")
        st.markdown("##### What a full-mark answer looks like")
        st.success(IDEAL[(q, item["form"] if q != "q5" else "")])
    with right:
        st.markdown(f"**Rubric (Question {q[1]})**")
        for pts in (2, 1, 0):
            st.markdown(f"- **{pts}**: {RUBRICS[item['q']][pts]}")
        with st.form(f"form_t_{item['id']}"):
            old = prev.get("score", "")
            score = st.radio("Score", [2, 1, 0], horizontal=True,
                             index=[2, 1, 0].index(int(old)) if old else None)
            note = st.text_input("Note (optional)", prev.get("note", ""))
            if st.form_submit_button("Save and next", type="primary"):
                if score is None:
                    st.warning("Pick a score first.")
                else:
                    save_rating(path, dict(rater=rater, item_id=item["id"],
                                           pid=item["pid"],
                                           field=item["field"], score=score,
                                           codes_first="", codes_revised="",
                                           flags="", note=note))
                    advance("t", tests)
                    st.rerun()

with tab_f:
    item, prev = navigator(frees, "f")
    prompt = F_PROMPTS[item["field"]]
    codes = ["CORRECT"] + prompt["labels"] + ["OTHER_ERROR", "NO_ANSWER"]
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"##### Lesson prompt {item['field']} (during the "
                    f"lesson, before any feedback)")
        st.markdown(f"**Situation the participant had just worked on.** "
                    f"{prompt['context']}")
        with st.container(border=True):
            st.markdown(f"**👉 Prompt they answered:** {prompt['question']}")
        st.caption("They wrote a first answer, got feedback, then wrote one "
                   "revised answer. Code each of the two answers below.")
        st.markdown("**First answer** (before feedback)")
        st.info(item["first"].strip() or "*(empty)*")
        st.markdown("**Revised answer** (after feedback)")
        same = item["first"].strip() == item["revised"].strip()
        st.info((item["revised"].strip() or "*(empty)*")
                + ("\n\n*(identical to first answer)*" if same else ""))
        st.markdown("##### What a correct answer looks like")
        st.success(prompt["model"])
    with right:
        st.markdown("**Codes** (pick all that apply)")
        for c in codes:
            st.markdown(f"- `{c}`: {CODE_HELP[c]}")
        with st.form(f"form_f_{item['id']}"):
            split = lambda s: [x for x in s.split(";") if x in codes]
            first = st.multiselect("First answer", codes,
                                   split(prev.get("codes_first", "")))
            revised = st.multiselect("Revised answer", codes,
                                     split(prev.get("codes_revised", "")))
            flags = [f for f in FLAGS
                     if st.checkbox(f, f in prev.get("flags", ""))]
            note = st.text_input("Note (optional)", prev.get("note", ""))
            if st.form_submit_button("Save and next", type="primary"):
                if not first or not revised:
                    st.warning("Code both answers first.")
                else:
                    save_rating(path, dict(rater=rater, item_id=item["id"],
                                           pid=item["pid"],
                                           field=item["field"], score="",
                                           codes_first=";".join(first),
                                           codes_revised=";".join(revised),
                                           flags=";".join(flags), note=note))
                    advance("f", frees)
                    st.rerun()

with tab_o:
    st.caption("Read everything first, then tag each answer with short "
               "theme names (comma-separated). Keep tags consistent; "
               "merge them into 3–5 themes at the end.")
    which = st.radio("Question", list(O_QUESTIONS), horizontal=True,
                     format_func=str.upper)
    st.markdown(f"**{which.upper()}.** {O_QUESTIONS[which]}")
    for k, item in enumerate(i for i in opens if i["field"] == which):
        prev = done.get(item["id"], {})
        c1, c2 = st.columns([3, 2])
        c1.write(f"{k + 1}. {item['answer'] or '*(empty)*'}")
        tags = c2.text_input("Themes", prev.get("note", ""),
                             key=f"o_{item['id']}",
                             label_visibility="collapsed",
                             placeholder="e.g. examples helped, feedback")
        if tags != prev.get("note", ""):
            save_rating(path, dict(rater=rater, item_id=item["id"],
                                   pid=item["pid"], field=item["field"],
                                   score="", codes_first="", codes_revised="",
                                   flags="", note=tags))
            done = load_ratings(path)

with tab_a:
    files = sorted(glob.glob(os.path.join(HERE, "ratings_*.csv")))
    st.write(f"Rating files found: {', '.join(map(os.path.basename, files)) or 'none'}")
    if len(files) >= 2:
        a, b = (pd.read_csv(f, dtype=str, keep_default_na=False)
                for f in files[:2])
        m = a.merge(b, on="item_id", suffixes=("_a", "_b"))
        t = m[(m["score_a"] != "") & (m["score_b"] != "")]
        if len(t):
            agree = (t["score_a"] == t["score_b"]).mean()
            cats = ["0", "1", "2"]
            pa = t["score_a"].value_counts(normalize=True)
            pb = t["score_b"].value_counts(normalize=True)
            pe = sum(pa.get(c, 0) * pb.get(c, 0) for c in cats)
            kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
            st.metric("Test scores: items rated by both", len(t))
            st.write(f"Exact agreement **{agree:.0%}** · Cohen's κ "
                     f"**{kappa:.2f}**")
            number = {i["id"]: k + 1 for k, i in enumerate(tests)}
            dis = t[t["score_a"] != t["score_b"]].assign(
                item=lambda d: d["item_id"].map(number))[
                ["item", "item_id", "score_a", "score_b"]]
            st.markdown("**Disagreements to discuss** (open them with "
                        "*Item #* in the Tests tab)")
            st.dataframe(dis, hide_index=True)
        f = m[(m["codes_first_a"] != "") & (m["codes_first_b"] != "")]
        if len(f):
            same = ((f["codes_first_a"] == f["codes_first_b"])
                    & (f["codes_revised_a"] == f["codes_revised_b"])).mean()
            st.write(f"F1–F3: {len(f)} items coded by both, identical codes "
                     f"on **{same:.0%}**")
    else:
        st.info("Needs two raters' files in this folder.")
