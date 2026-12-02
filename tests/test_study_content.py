"""Checks on everything a participant sees, and full sessions for every condition order."""
import json
import re
from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from xai import analysis, questions, storage

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
EXP = json.loads((ROOT / "artifacts" / "explanations.json").read_text())
CASES, BLOCKS, LABELS = EXP["cases"], EXP["blocks"], EXP["labels"]
FEATURE = {v: k for k, v in LABELS.items()}
STUDY_CASES = [c for b in BLOCKS for c in (b["explained"], b["forward"])]

# Raw dataset codes that must never reach participants.
RAW_CODES = ["0<=X", "<0", ">=", "<=", "/", "existing paid", "for free", "co applicant",
             "stores", "radio/tv"]
RAW_VALUES = {"no checking", "all paid", "bank", "own", "rent", "skilled", "unskilled resident"}


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")


# ---------- the scenarios ----------

def test_blocks_use_eight_different_cases():
    assert len(BLOCKS) == 4
    assert len(set(STUDY_CASES)) == 8 and all(c in CASES for c in STUDY_CASES)


def test_each_part_mixes_correct_and_incorrect_decisions():
    explained = [CASES[b["explained"]] for b in BLOCKS]
    wrong = [c["approved"] != c["actual_good"] for c in explained]
    assert any(wrong) and not all(wrong)
    assert {c["approved"] for c in explained} == {True, False}
    assert {CASES[b["forward"]]["approved"] for b in BLOCKS} == {True, False}


@pytest.mark.parametrize("cid", list(CASES))
def test_applicant_details_are_plain_language(cid):
    for feature, value in CASES[cid]["applicant"].items():
        assert value.strip(), feature
        for code in RAW_CODES:
            if code == "/" and feature == "installment_commitment":
                continue
            assert code not in value, f"{LABELS[feature]}: {value!r} contains raw code {code!r}"
        assert value not in RAW_VALUES, f"{LABELS[feature]}: raw value {value!r}"
    assert not re.search(r"\b1 years\b", " ".join(CASES[cid]["applicant"].values()))


@pytest.mark.parametrize("cid", list(CASES))
def test_lime_rules_are_readable(cid):
    for r in CASES[cid]["lime"]:
        assert "<=" not in r["rule"] and ">=" not in r["rule"] and ".00" not in r["rule"], r["rule"]
        assert not re.search(r"\d\.\d", r["rule"]), r["rule"]
        assert "=" not in r["rule"], r["rule"]


@pytest.mark.parametrize("cid", list(CASES))
def test_shap_adds_up_to_the_prediction(cid):
    c = CASES[cid]
    assert abs(EXP["shap_base"] + sum(c["shap"].values()) - c["proba_approve"]) < 1e-6


@pytest.mark.parametrize("cid", list(CASES))
def test_plain_language_matches_the_model(cid):
    c = CASES[cid]
    n = c["narrative"]
    assert f"**{'approve' if c['approved'] else 'reject'}**" in n["headline"]
    assert f"{max(c['proba_approve'], 1 - c['proba_approve']):.0%}" in n["headline"]
    top = sorted(c["shap"], key=lambda f: -abs(c["shap"][f]))[:3]
    for reason, f in zip(n["reasons"], top):
        assert reason.startswith(f"**{LABELS[f]}: {c['applicant'][f]}**"), reason
        assert ("towards approval" if c["shap"][f] > 0 else "towards rejection") in reason
    assert "(" not in n["reasons"][0].split("**")[1] or "DM" in n["reasons"][0]
    assert ("approval outweighed" in n["summary"]) == c["approved"] or "usual leaning" in n["summary"]


@pytest.mark.parametrize("cid", [b["explained"] for b in BLOCKS])
def test_factor_question_offers_both_top_factors(cid):
    options, shap_top, lime_top = questions.factor_options(CASES[cid])
    assert len(options) == 4 and len(set(options)) == 4
    assert shap_top in options and lime_top in options


# ---------- design ----------

def test_condition_orders_are_a_balanced_latin_square():
    orders = storage.ORDERS
    for position in range(4):
        assert sorted(o[position] for o in orders) == [0, 1, 2, 3]
    followers = [pair for o in orders for pair in pairwise(o)]
    assert len(followers) == len(set(followers)) == 12  # every condition follows every other exactly once


# ---------- full sessions ----------

def pick(radio, i):
    radio.set_value(FEATURE.get(radio.options[i], radio.options[i]))


def button(at, label):
    return next(b for b in at.button if b.label == label)


def run_session(answer_index):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["mode"] = "study"
    at.run()
    at.checkbox[0].check().run()
    button(at, "Start").click().run()
    for r in at.radio:
        pick(r, answer_index % len(r.options))
    at.run()
    button(at, "Continue").click().run()
    for _ in range(4):
        for page in ("review", "predict"):
            for r in at.radio:
                pick(r, answer_index % len(r.options))
            at.run()
            assert not at.exception, at.exception
            button(at, "Next").click().run()
    for i, r in enumerate(at.radio):
        r.set_value(r.options[(i + answer_index) % 3])
    at.text_area[0].input("Test comment").run()
    button(at, "Submit my answers").click().run()
    assert at.title[0].value == "Thank you!"
    assert "Some of the system's recommendations you saw were wrong" in " ".join(m.value for m in at.markdown)


def test_four_participants_cover_every_order_and_are_analysable():
    for i in range(4):
        run_session(i)
    df = storage.export()
    assert storage.counts() == (4, 4)
    assert sorted(df.groupby("pid")["order_idx"].first()) == [0, 1, 2, 3]

    per_condition = df[df["condition"].isin(storage.CONDITIONS)].groupby(["pid", "condition"])["item"].apply(set)
    for (pid, cond), items in per_condition.items():
        assert {"top_factor_answer", "top_factor_correct", "top_factor_matches_lime",
                "forward_guess", "forward_confidence", "forward_correct", "understand_self"} <= items
        assert set(analysis.TRUST) <= items
        assert (set(analysis.SATISFACTION) <= items) == (cond != "black_box"), (cond, items)

    scale = df[df["item"].isin(analysis.TRUST + analysis.SATISFACTION + ["understand_self", "forward_confidence"])]
    assert scale["value"].astype(int).between(1, 5).all()
    assert (df.loc[df["item"] == "comment", "value"] == "Test comment").all()

    res = analysis.analyse(df)
    assert res["participants"] == 4
    assert set(res["condition_means"]) == set(storage.CONDITIONS)


def test_factor_answer_is_scored_against_the_explanation_shown():
    rows = []
    for cond, shap_ok, lime_ok in [("lime", "False", "True"), ("shap", "True", "False")]:
        rows += [("p", 0, cond, "1", "top_factor_correct", shap_ok), ("p", 0, cond, "1", "top_factor_matches_lime", lime_ok)]
        rows += [("p", 0, cond, "1", k, "3") for k in analysis.TRUST + ["understand_self"]]
        rows += [("p", 0, cond, "1", "forward_correct", "True")]
    df = pd.DataFrame(rows, columns=["pid", "block", "condition", "case_id", "item", "value"])
    scores = analysis.score(df).set_index("condition")
    assert scores.loc["lime", "factor_correct"] == 1 and scores.loc["shap", "factor_correct"] == 1


# ---------- cleanup of unfinished sessions ----------

def test_cleanup_deletes_only_unfinished_sessions(capsys, monkeypatch):
    from xai import cleanup
    done, _ = storage.new_participant()
    storage.save(done, 0, "lime", "1", {"trust_1": 3})
    storage.complete(done)
    left, _ = storage.new_participant()
    storage.save(left, 0, "lime", "1", {"trust_1": 2})

    monkeypatch.setattr("sys.argv", ["cleanup"])
    cleanup.main()
    assert storage.counts() == (2, 1)  # dry run deletes nothing
    monkeypatch.setattr("sys.argv", ["cleanup", "--delete"])
    cleanup.main()
    assert storage.counts() == (1, 1)
    assert set(storage.export()["pid"]) == {done}


# ---------- withdrawal by participant code ----------

def test_final_page_shows_the_stored_participant_code():
    run_session(0)
    pid = storage.export()["pid"].iloc[0]
    # re-run a session's final page to read what was shown
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["mode"] = "study"
    at.session_state["step"] = "done"
    at.session_state["pid"] = pid
    at.run()
    shown = " ".join(m.value for m in at.markdown)
    assert f">{pid}<" in shown and f"Your participant code is {pid}" in shown
    assert "within 7 days" in shown


def test_withdraw_deletes_only_that_participant(capsys, monkeypatch):
    from xai import cleanup
    keep, _ = storage.new_participant()
    storage.save(keep, 0, "lime", "1", {"trust_1": 3})
    storage.complete(keep)
    leave, _ = storage.new_participant()
    storage.save(leave, 0, "lime", "1", {"trust_1": 2, "trust_2": 4})
    storage.complete(leave)

    monkeypatch.setattr("sys.argv", ["cleanup", "--withdraw", f"  {leave.upper()} "])  # as typed in an email
    cleanup.main()
    assert "2 answers deleted" in capsys.readouterr().out
    assert set(storage.export()["pid"]) == {keep} and storage.counts() == (1, 1)

    monkeypatch.setattr("sys.argv", ["cleanup", "--withdraw", "nope1234"])
    cleanup.main()
    assert "No participant" in capsys.readouterr().out


def test_consent_and_information_promise_the_same_withdrawal_and_storage():
    from xai import study_text as t
    info, consent, debrief = t.INFORMATION, " ".join(t.CONSENT_STATEMENTS), t.debrief("abcd1234")
    for text in (info, consent, debrief):
        assert f"{t.WITHDRAW_DAYS} days" in text
    for text in (info, consent):
        assert "Supabase" in text and "Streamlit" in text and f"{t.RETENTION_YEARS} years" in text
    assert "cannot be withdrawn, because" not in consent
    assert "no foreseeable risks" not in info.lower()
    assert "MABS" in debrief and "support" in info


# ---------- closed until ethical approval ----------

def online(monkeypatch, secrets=None):
    monkeypatch.setattr(storage, "backend", lambda: "Supabase (Postgres)")
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in (secrets or {}).items():
        at.secrets[k] = v
    return at


def test_online_study_is_closed_until_study_open_is_set(monkeypatch):
    at = online(monkeypatch)
    at.query_params["mode"] = "study"
    at.run()
    assert "not open yet" in " ".join(m.value for m in at.markdown)
    assert not at.checkbox and storage.counts() == (0, 0)


def test_online_study_opens_with_the_secret(monkeypatch):
    at = online(monkeypatch, {"STUDY_OPEN": "true"})
    at.query_params["mode"] = "study"
    at.run()
    assert at.checkbox and "not open yet" not in " ".join(m.value for m in at.markdown)


def test_researcher_preview_works_while_closed(monkeypatch):
    at = online(monkeypatch)
    at.session_state["mode"] = "Participant preview"
    at.run()
    assert at.checkbox, "preview should show the consent page even while the study is closed"


# ---------- application sections and part briefs ----------

def test_sections_cover_every_field_exactly_once():
    from xai.data import SECTIONS
    grouped = [f for _, features in SECTIONS for f in features]
    assert len(grouped) == len(set(grouped))
    for case in CASES.values():
        assert set(grouped) == set(case["applicant"]), "every shown field belongs to one section"


def test_every_part_shows_its_brief_and_the_sectioned_form():
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["mode"] = "study"
    at.run()
    at.checkbox[0].check().run()
    button(at, "Start").click().run()
    for r in at.radio:
        pick(r, 0)
    at.run()
    button(at, "Continue").click().run()
    seen = set()
    for _ in range(4):
        cond = at.session_state["order"][at.session_state["block"]]
        page = " ".join(m.value for m in at.markdown)
        assert "Step 1 of 2" in page and "Read the loan application" in page
        assert ("without an explanation" in page) == (cond == "black_box")
        assert all(f">{t}<" in page for t in ("Loan details", "Financial situation", "Personal and employment"))
        seen.add(cond)
        for r in at.radio:
            pick(r, 0)
        at.run()
        button(at, "Next").click().run()
        page = " ".join(m.value for m in at.markdown)
        assert "Step 2 of 2" in page and "recommendation is hidden" in page
        assert ">Loan details<" in page
        for r in at.radio:
            pick(r, 0)
        at.run()
        button(at, "Next").click().run()
    assert seen == set(storage.CONDITIONS)


@pytest.mark.parametrize("cid", list(CASES))
def test_values_start_with_a_capital_letter(cid):
    for feature, value in CASES[cid]["applicant"].items():
        assert not value[:1].islower(), f"{LABELS[feature]}: {value!r}"


def test_every_field_name_shows_its_definition():
    from xai.data import DEFINITIONS, SECTIONS
    fields = [f for _, features in SECTIONS for f in features]
    assert set(DEFINITIONS) == set(fields) and all(DEFINITIONS[f].strip() for f in fields)
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["mode"] = "study"
    at.run()
    at.checkbox[0].check().run()
    button(at, "Start").click().run()
    for r in at.radio:
        pick(r, 0)
    at.run()
    button(at, "Continue").click().run()
    sheet = next(m.value for m in at.markdown if "Loan application" in m.value and "dl class" in m.value)
    assert sheet.count("class='term'") == len(fields) and sheet.count("class='info-mark'") == 1
    assert "Unsure what a term means?" in sheet
