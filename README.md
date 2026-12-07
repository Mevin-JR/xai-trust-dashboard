# XAI Trust Dashboard

Practicum prototype for *Evaluating the Effectiveness of Explainable AI in Improving User Trust and
Understanding of Machine Learning Predictions*. It is both the deliverable and the user-study platform:
participants see loan decisions from a black-box model with no explanation, a LIME explanation, a SHAP
explanation, or a plain-language explanation generated from SHAP values.

## Run

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Developed and tested on Python 3.12.

```bash
uv sync                            # install dependencies (macOS also needs: brew install libomp)
uv run python -m xai.eda           # dataset summary and figures -> artifacts/eda/
uv run python -m xai.train         # train and compare models -> artifacts/model.joblib, model_comparison.json
uv run python -m xai.explain       # pick study cases, precompute explanations, SHAP global + waterfall plots
uv run python -m xai.consistency   # LIME vs SHAP agreement on the study cases -> artifacts/lime_shap_consistency.*
uv run streamlit run app.py        # open http://localhost:8501
uv run python -m xai.analysis      # statistical analysis of completed responses -> artifacts/analysis/
                                   #   --since YYYY-MM-DD leaves out sessions started before that day (pilot)
                                   #   --csv responses.csv analyses a CSV exported from the researcher view
uv run python -m xai.cleanup       # list unfinished sessions; add --delete at the end of data collection
uv run python -m xai.cleanup --withdraw CODE   # participant withdrawal: delete all answers under their code
uv run pytest                      # 97 tests: explanations, study flow, storage, analysis, progress tracking
```

The pipeline is deterministic (fixed seeds): rerunning `train`, `explain` and `consistency` reproduces the
committed artifacts. The dataset is cached in `data/openml/`, so no download is needed.

- `http://localhost:8501` opens the researcher view (sidebar with three modes, see below).
- `http://localhost:8501/?mode=study` is the participant link: study flow only, no sidebar.

Locally, with no `DATABASE_URL`, responses go to `data/responses.db` (SQLite) and the study is always open.
To read the live study data locally (for the analysis), put the same `DATABASE_URL` in
`.streamlit/secrets.toml`. The tests always use a temporary database, even when that file exists.

## Researcher view

| Mode | What it does |
| --- | --- |
| **Explore** | The 10 study cases with LIME, SHAP and plain-language explanations side by side, model metrics and global SHAP importance |
| **Participant preview** | Runs the study exactly as participants see it, even while the study is closed (its answers are saved like any other session) |
| **Analysis** | Read-only view of the live data: started / completed / in progress / abandoned, the page where unfinished participants stopped, completers per condition order, sessions per day, participant background; **Run analysis** runs the statistics below and offers the results (JSON) and per-participant scores (CSV) for download. A date filter leaves out pilot sessions |

The sidebar also shows the participant link, the participant counts and a **Download responses (CSV)** button.

## Deployment (Streamlit Community Cloud)

Live app: https://xai-trust-dashboard.streamlit.app (participant link: add `/?mode=study`).

Set three secrets in the app's **Settings > Secrets** (locally, in `.streamlit/secrets.toml`, which git ignores):

```toml
DATABASE_URL = "postgresql://postgres.<project-ref>:<password>@<region>.pooler.supabase.com:5432/postgres"
RESEARCHER_PASSWORD = "<choose one>"
STUDY_OPEN = "false"
```

- `STUDY_OPEN` keeps the participant link closed ("not open yet") until it is `"true"`. The researcher's
  Participant preview still works while closed. Locally (SQLite) the study is always open.
- `DATABASE_URL` is Supabase's **Session pooler** connection string (IPv4; the direct connection is IPv6-only).
  Tables are created on first use, with row-level security on so Supabase's public API cannot read them.
  Without it, responses go to `data/responses.db`, which Streamlit Cloud wipes on restart.
- `RESEARCHER_PASSWORD` protects the researcher view (it shows every response). Without it, it is open.
- `requirements.txt` is exported from `uv.lock`: `uv export --no-hashes --no-dev --no-emit-project -o requirements.txt`.
- **Reboot the app after each push** (Manage app > ⋮ > Reboot app). Streamlit Cloud reruns `app.py` on a push
  but keeps already-imported modules such as `xai/data.py` in memory, which can break imports.
- Free-tier sleep: the app sleeps after about 12 hours without visitors (one click wakes it); a Supabase free
  project pauses after about 7 days without database activity (restore it from the Supabase dashboard).

## How it works

| File | Purpose |
| --- | --- |
| `xai/data.py` | Loads German Credit (OpenML `credit-g`); readable feature names, values (sentence case), the three application sections and the term definitions shown on hover |
| `xai/train.py` | Logistic Regression baseline vs Random Forest vs XGBoost (5-fold CV grid search); keeps the better ensemble as the black box |
| `xai/explain.py` | Selects 10 test cases (correct and incorrect approvals/rejections), computes SHAP (TreeExplainer, summed back to original features) and LIME (fixed seed, 5,000 samples) |
| `xai/narrative.py` | Plain-language layer: template sentences from the top 3 SHAP factors, strength wording from each factor's share of total attribution |
| `xai/eda.py` | Dataset summary (class balance, missing values, distributions, good-credit rate by category) |
| `xai/consistency.py` | Compares LIME and SHAP top factors per case (top-1 match, top-3 overlap, direction) |
| `xai/questions.py` | "Most influential factor" options: SHAP's and LIME's top factor plus distractors |
| `xai/study_text.py` | Every participant-facing text: information sheet, consent statements, debrief, withdrawal and retention terms |
| `xai/storage.py` | Anonymous storage (Supabase Postgres online, SQLite locally) and the balanced Latin-square order of the four conditions |
| `xai/progress.py` | Participation tracking for the Analysis mode: how far each participant got and where they stopped |
| `xai/analysis.py` | Friedman / Cochran's Q across conditions, Wilcoxon vs black box (Holm), usefulness ranks, Spearman satisfaction vs trust, Cronbach's alpha |
| `xai/cleanup.py` | Deletes unfinished sessions and withdrawn participants (as promised in the ethics application) |
| `app.py` | Streamlit app: researcher view (Explore, Participant preview, Analysis) and the participant study |

**Design choices**

- `personal_status` (sex / marital status) and `foreign_worker` are excluded from the model so no
  explanation rests on protected attributes.
- Explanations are precomputed so every participant sees identical explanations (LIME is otherwise
  random between runs) and the app responds instantly.
- Plain-language sentences only restate SHAP values (feature, direction, relative strength) and avoid
  causal wording, so they are always faithful to the model.
- Term definitions say what a field means, never how it affects the decision, and are the same in every
  condition, so they cannot favour one explanation type.

## Study flow (about 10-15 minutes)

1. Consent page (information sheet and six consent statements), then two background questions (familiarity
   with AI, lending experience).
2. Four parts, one per condition, in counterbalanced order. Each page opens with a short brief ("Step 1 of 2" /
   "Step 2 of 2"). The loan application is grouped into Loan details, Financial situation, and Personal and
   employment; hovering (or tapping) a field name shows a one-line definition. Each part has two pages:
   - **Review**: an applicant, the system's recommendation and the condition's explanation, then
     "which factor mattered most?", 6 trust items adapted from Jian et al. (2000), a self-rated understanding
     item, and 4 explanation-satisfaction items adapted from Hoffman et al. (2018) for the explained conditions.
     The factor answer is scored against the explanation shown: LIME's top factor in the LIME condition,
     SHAP's top factor otherwise.
   - **Predict**: a new applicant with the recommendation hidden; the participant predicts the system's
     decision and rates their confidence (forward simulation, scored automatically).
3. Rank LIME, SHAP and plain language by usefulness, and an optional comment.
4. Debrief with a participant code; the participant can withdraw within 7 days by emailing that code
   (`xai.cleanup --withdraw CODE`).

All rating scales have **5 named points** (e.g. Strongly disagree ... Strongly agree), stored as numbers 1-5.
Reverse-scored trust items end in `_rev` and are recoded as 6 - x in the analysis.

Responses are stored in long format (`pid, block, condition, case_id, item, value, recorded_at`): block -1 is
the background page, blocks 0-3 the four parts, block 4 the final page. A participants table holds each
session's order and start and completion times. Exported CSVs (`data/*.csv`) and analysis outputs
(`artifacts/analysis/`) contain participant data and are kept out of git.

## Model results (test set, 200 applicants)

See `artifacts/model_comparison.json`. Random Forest was chosen (CV ROC-AUC 0.796; test ROC-AUC 0.784,
accuracy 0.705). Logistic Regression scored close (CV 0.788), which is worth discussing as part of the
accuracy-interpretability trade-off.
