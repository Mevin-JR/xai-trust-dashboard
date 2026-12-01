"""Remove unfinished sessions, and withdraw a participant on request, as set out in the ethics application.

Unfinished sessions are already excluded from the analysis; this deletes them from the database at the end of
data collection. Run without --delete first to see what would be removed.

Run: uv run python -m xai.cleanup                    (dry run: lists unfinished sessions)
     uv run python -m xai.cleanup --delete           (deletes them)
     uv run python -m xai.cleanup --withdraw CODE    (deletes every answer stored under a participant's code;
                                                       then delete the participant's email)
Online data: set DATABASE_URL to the Supabase connection string first.
"""
import argparse

from sqlalchemy import text

from . import storage


def unfinished(con):
    return con.execute(text("SELECT pid, started_at FROM participants WHERE completed_at IS NULL "
                            "ORDER BY started_at")).all()


def withdraw(code: str) -> int:
    """Delete one participant and all their answers. Returns the number of answers deleted."""
    code = code.strip().lower()
    with storage._engine().begin() as con:
        found = con.execute(text("SELECT COUNT(*) FROM participants WHERE pid = :pid"), {"pid": code}).scalar_one()
        if not found:
            return -1
        n = con.execute(text("DELETE FROM responses WHERE pid = :pid"), {"pid": code}).rowcount
        con.execute(text("DELETE FROM participants WHERE pid = :pid"), {"pid": code})
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--delete", action="store_true", help="delete the unfinished sessions")
    parser.add_argument("--withdraw", metavar="CODE", help="delete every answer stored under this participant code")
    args = parser.parse_args()

    if args.withdraw:
        n = withdraw(args.withdraw)
        if n < 0:
            print(f"No participant with code {args.withdraw!r} in {storage.backend()}. Check the code for typos.")
        else:
            print(f"Withdrawn: participant {args.withdraw.strip().lower()} and {n} answers deleted from "
                  f"{storage.backend()}. Now delete the participant's email.")
        return

    with storage._engine().begin() as con:
        rows = unfinished(con)
        print(f"Database: {storage.backend()}. Unfinished sessions: {len(rows)}")
        for pid, started in rows:
            print(f"  {pid}  started {started}")
        if args.delete and rows:
            for table in ("responses", "participants"):  # answers first, while their participants still exist
                con.execute(text(f"DELETE FROM {table} WHERE pid IN (SELECT pid FROM participants "
                                 f"WHERE completed_at IS NULL)"))
            print(f"Deleted {len(rows)} unfinished sessions and their answers.")
        elif rows:
            print("Dry run: nothing deleted. Add --delete to remove them.")


if __name__ == "__main__":
    main()
