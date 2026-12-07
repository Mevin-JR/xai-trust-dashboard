"""Participation tracking for the researcher's Analysis mode: who started, who finished, and where the
others stopped. Read-only: it never changes the stored data.

Every page of the study saves its answers when the participant moves on, so the last saved page tells us how
far each participant got, and the page after it is the one they stopped on.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import storage

# The pages in study order. A participant row exists once the consent page is passed ("Start").
PAGES = (["Background questions"]
         + [f"Part {b} {step}" for b in range(1, 5) for step in ("review", "predict")]
         + ["Final questions"])
COMPLETED = "Completed"
# A session with no activity for this long is treated as abandoned rather than still in progress.
IDLE = timedelta(minutes=60)


def _page_saved(block: int, items: set) -> int:
    """Index in PAGES of the page whose answers these rows are."""
    if block < 0:
        return 0
    if block >= 4:
        return len(PAGES) - 1
    predict = any(i.startswith("forward_") for i in items)
    return 1 + 2 * block + (1 if predict else 0)


def _time(value) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return None
    return datetime.fromisoformat(str(value))


def participant_progress(participants: pd.DataFrame, responses: pd.DataFrame, now: datetime | None = None
                         ) -> pd.DataFrame:
    """One row per participant: how far they got, the page they stopped on, and their status."""
    now = now or datetime.now(timezone.utc)
    saved = {}
    if not responses.empty:
        for (pid, block), rows in responses.groupby(["pid", "block"]):
            page = _page_saved(int(block), set(rows["item"]))
            last = max(_time(t) for t in rows["recorded_at"])
            best, when = saved.get(pid, (-1, None))
            saved[pid] = (max(best, page), max(when, last) if when else last)

    out = []
    for p in participants.itertuples():
        started, completed = _time(p.started_at), _time(p.completed_at)
        last_page, last_saved = saved.get(p.pid, (-1, None))
        last_activity = max(t for t in (started, last_saved, completed) if t)
        if completed:
            status, stopped_on = "Completed", COMPLETED
        else:
            stopped_on = PAGES[min(last_page + 1, len(PAGES) - 1)]
            status = "In progress" if now - last_activity < IDLE else "Abandoned"
        out.append({
            "code": p.pid, "order": int(p.order_idx) + 1, "started": started, "status": status,
            "pages_done": last_page + 1, "stopped_on": stopped_on,
            "minutes": round((completed - started).total_seconds() / 60, 1) if completed else None,
            "last_activity": last_activity,
        })
    return pd.DataFrame(out, columns=["code", "order", "started", "status", "pages_done", "stopped_on",
                                      "minutes", "last_activity"])


def reached(progress: pd.DataFrame) -> pd.DataFrame:
    """How many participants reached each page (the drop-off funnel). Everyone who gave consent reaches the
    background questions; reaching a later page means every page before it was submitted."""
    rows = [{"page": page, "participants": int((progress["pages_done"] >= i).sum())}
            for i, page in enumerate(PAGES)]
    rows.append({"page": COMPLETED, "participants": int((progress["status"] == "Completed").sum())})
    return pd.DataFrame(rows)


def stopped(progress: pd.DataFrame) -> pd.DataFrame:
    """Where the participants who did not finish stopped, split into abandoned and still in progress."""
    left = progress[progress["status"] != "Completed"]
    table = (left.groupby(["stopped_on", "status"]).size().unstack(fill_value=0)
             .reindex(index=PAGES, columns=["Abandoned", "In progress"], fill_value=0))
    return table[table.sum(axis=1) > 0]


def order_balance(progress: pd.DataFrame) -> pd.DataFrame:
    """Completed participants per counterbalanced condition order."""
    done = progress[progress["status"] == "Completed"]["order"].value_counts()
    names = {"black_box": "No explanation", "lime": "LIME", "shap": "SHAP", "plain_language": "Plain language"}
    return pd.DataFrame([{"order": i + 1,
                          "sequence": " → ".join(names[storage.CONDITIONS[c]] for c in seq),
                          "started": int((progress["order"] == i + 1).sum()),
                          "completed": int(done.get(i + 1, 0))}
                         for i, seq in enumerate(storage.ORDERS)])


def background(responses: pd.DataFrame, completed_codes, familiarity: list[str], lending: list[str]) -> dict:
    """Background answers of the completed participants, counted per answer option."""
    bg = responses[(responses["condition"] == "background") & responses["pid"].isin(completed_codes)]
    out = {}
    for item, labels in (("ai_familiarity", familiarity), ("lending_experience", lending)):
        values = bg[bg["item"] == item]["value"]
        # Familiarity is stored as its scale position (1-5); lending experience as the option text.
        if item == "ai_familiarity":
            values = values.map(lambda v: labels[int(float(v)) - 1] if str(v).replace(".", "").isdigit() else v)
        out[item] = values.value_counts().reindex(labels, fill_value=0)
    return out
