"""Participation tracking for the Analysis mode: how far each participant got and where they stopped."""
from datetime import datetime, timedelta, timezone

import pandas as pd
from streamlit.testing.v1 import AppTest

from pathlib import Path
from xai import progress, storage

APP = str(Path(__file__).resolve().parent.parent / "app.py")
NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


def at(minutes_ago):
    return (NOW - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")


def session(pid, order, started, pages, completed=None, last=None):
    """Rows as storage writes them: background (block -1), then review/predict per block, then final (4)."""
    rows = []
    for i in range(pages):
        if i == 0:
            block, items = -1, ["ai_familiarity", "lending_experience"]
        elif i == 9:
            block, items = 4, ["rank_lime", "comment"]
        else:
            block = (i - 1) // 2
            items = ["forward_guess", "forward_correct"] if (i - 1) % 2 else ["trust_1", "understand_self"]
        rows += [(pid, block, "x", "", item, "1", last or started) for item in items]
    return {"pid": pid, "order_idx": order, "started_at": started, "completed_at": completed}, rows


def build(*sessions):
    people, rows = zip(*sessions)
    responses = pd.DataFrame([r for rs in rows for r in rs],
                             columns=["pid", "block", "condition", "case_id", "item", "value", "recorded_at"])
    return pd.DataFrame(people), responses


def test_each_page_is_tracked_and_the_next_page_is_where_they_stopped():
    sessions = [session(f"p{n}", n % 4, at(300), n) for n in range(10)]
    people, responses = build(*sessions)
    prog = progress.participant_progress(people, responses, now=NOW).set_index("code")
    expected = progress.PAGES  # p0 saved nothing -> stopped on the background page, and so on
    for n in range(10):
        assert prog.loc[f"p{n}", "pages_done"] == n
        assert prog.loc[f"p{n}", "stopped_on"] == expected[min(n, len(expected) - 1)]
        assert prog.loc[f"p{n}", "status"] == "Abandoned"


def test_completed_in_progress_and_abandoned():
    people, responses = build(
        session("done", 0, at(40), 10, completed=at(20)),
        session("active", 1, at(15), 3, last=at(5)),
        session("gone", 2, at(500), 1),
    )
    prog = progress.participant_progress(people, responses, now=NOW).set_index("code")
    assert prog.loc["done", "status"] == "Completed" and prog.loc["done", "minutes"] == 20
    assert prog.loc["done", "stopped_on"] == progress.COMPLETED
    assert prog.loc["active", "status"] == "In progress" and prog.loc["active", "stopped_on"] == "Part 2 review"
    assert prog.loc["gone", "status"] == "Abandoned" and prog.loc["gone", "stopped_on"] == "Part 1 review"


def test_funnel_and_drop_off_tables():
    people, responses = build(
        session("a", 0, at(500), 10, completed=at(480)),
        session("b", 1, at(500), 1),
        session("c", 2, at(500), 1),
        session("d", 3, at(500), 0),
    )
    prog = progress.participant_progress(people, responses, now=NOW)
    funnel = progress.reached(prog).set_index("page")["participants"]
    assert funnel["Background questions"] == 4 and funnel["Part 1 review"] == 3
    assert funnel["Part 1 predict"] == 1 and funnel[progress.COMPLETED] == 1
    assert list(funnel) == sorted(funnel, reverse=True), "the funnel can only shrink"
    stopped = progress.stopped(prog)
    assert stopped.loc["Part 1 review", "Abandoned"] == 2 and stopped.loc["Background questions", "Abandoned"] == 1
    balance = progress.order_balance(prog)
    assert balance["started"].tolist() == [1, 1, 1, 1] and balance["completed"].tolist() == [1, 0, 0, 0]
    assert balance.loc[0, "sequence"].startswith("No explanation → LIME")


def researcher_app(monkeypatch):
    app = AppTest.from_file(APP, default_timeout=90)
    app.session_state["mode"] = "Analysis"
    return app


def test_analysis_mode_with_no_data():
    app = researcher_app(None)
    app.run()
    assert not app.exception
    assert any("No one has started" in m.value for m in app.info)


def test_analysis_mode_tracks_sessions_and_runs_the_analysis():
    from test_study_content import run_session
    run_session(0)
    run_session(1)
    storage.new_participant()  # someone who gave consent and left
    app = researcher_app(None)
    app.run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Started"] == "3" and metrics["Completed"] == "2"
    assert "Where participants stop" in " ".join(m.value for m in app.markdown)
    next(b for b in app.button if b.label == "Run analysis").click().run()
    assert not app.exception
    page = " ".join(m.value for m in app.markdown) + " ".join(w.value for w in app.warning)
    assert "Averages by condition" in page and "descriptive only" in page  # 2 people: no tests yet
