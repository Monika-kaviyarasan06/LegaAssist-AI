# LegalAssist AI — Autonomous Case Strategy Advisor

**Notebook build: `2026-07-20-selfcontained-frontend`**
(Check the first cell's output for this exact string to confirm you're running the
current version — see Troubleshooting below.)

A single Jupyter/Colab notebook that trains real models on your uploaded legal
judgment PDFs and serves both an inline styled report and a full live web frontend —
all from one file, with no external app server to deploy separately.

## What's in this notebook

| Section | What it does |
|---|---|
| 1–2 | Loads and cleans your real case PDFs from `data/raw/<category>/`; derives outcome labels (allowed/dismissed/etc.) directly from literal judgment text |
| 3 | TF-IDF + tokenized sequences, fit only on your uploaded documents |
| 4–5 | Trains a CNN and a Bi-LSTM to classify case category |
| 6 | Ensembles CNN+LSTM, shows a confusion matrix |
| 7–8 | TF-IDF precedent (similar-case) retrieval; outcome prediction from neighbours' real outcomes |
| 9 | Trains a per-category DRL (REINFORCE) policy for strategy recommendation |
| 10 | Explainable AI — transparent term-contribution and literal outcome-evidence extraction |
| 11 | `analyze_case()` — the full pipeline as one callable function |
| 12 | Renders a prediction as a styled case report (same design as the web app) inline in the notebook |
| 13 | Interactive widget: paste text or upload a file, get a live styled prediction in-notebook |
| 14 | **Launches the actual Flask web app** (real HTML/CSS pages, not a widget) from inside the notebook — opens automatically in a new tab in Colab |

No synthetic, sample, or placeholder data is used anywhere — every model is trained
exclusively on the PDFs you provide in `data/raw/`.

## Quick start (Google Colab)

1. Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → select `LegalAssist_AI.ipynb`.
2. **Runtime → Run all.**
3. When the early "Getting the project assets" cell prompts a file upload, upload `legalassist_data.zip` (contains `data/raw/<category>/*.pdf`).
4. Training runs automatically (CNN, LSTM, DRL policies) — takes roughly 1–3 minutes on Colab's default CPU runtime.
5. Section 14 starts the Flask server and opens the real frontend in a new browser tab automatically. If a popup was blocked, it also prints a direct link.

## Quick start (local Jupyter)

```bash
pip install tensorflow-cpu scikit-learn pdfplumber flask ipywidgets matplotlib nltk jupyter
jupyter notebook LegalAssist_AI.ipynb
```
Place your PDFs at `data/raw/<category>/*.pdf` next to the notebook first (or run the
asset-loading cell, which will tell you it can't auto-upload outside Colab and to
place the files manually). Run all cells; Section 14 will print `http://localhost:5000`.

## Using it on a new case

- **Section 13** (inline): paste text and click **Analyze Pasted Text**, or click
  **Upload File & Analyze** (uses Colab's native file picker automatically when
  running in Colab — see Troubleshooting for why this matters).
- **Section 14** (full web app): use the actual upload form / paste box on the page
  that opens. This is the polished version — emerald/brass/parchment design, a
  rotated "stamp" showing the predicted category, findings numbered I–V.

Either path runs a genuinely new prediction on text the model has never seen —
nothing is precomputed.

## Troubleshooting

**Section 14 says `'templates/' and/or 'static/' not found`, or no link ever appears.**
This notebook build fixed that permanently: the frontend's HTML/CSS/JS are embedded
directly in Section 14's code and written to disk every time that cell runs, so it no
longer depends on any uploaded zip or on files surviving a Colab runtime reset. If you
still see this message:
- You are almost certainly running an **older copy** of this notebook. Check the
  first cell's output for `LegalAssist AI notebook build: 2026-07-20-selfcontained-frontend`.
  If that line is missing, close the tab, re-download the notebook, and re-upload it
  into a **fresh** runtime (`Runtime → Disconnect and delete runtime` first).
- Colab keeps whatever was loaded into the browser tab in memory — re-running cells
  in an old tab, or re-uploading without resetting the runtime, will not pick up a
  new file.

**Section 13's file upload says "upload failed."**
This is a known Colab limitation: the standard `ipywidgets` file-upload control does
not work inside Colab's notebook output, regardless of the file you pick. Section 13
detects Colab automatically and uses Colab's own `files.upload()` picker instead,
which works correctly — just click **Upload File & Analyze** and use the picker that
appears. This only affects Section 13; Section 14's frontend uses a normal browser
file input and is unaffected.

**Training accuracy is high but validation accuracy is low / near zero.**
This is expected, not a bug. With ~39 documents across 4 categories, the CNN/LSTM
will largely memorize the training set. The similarity-retrieval and literal
outcome-evidence extraction (Sections 7–8, Finding III/IV in the report) are exact
and traceable to your real documents regardless of dataset size; treat the
classification and DRL strategy rankings as a grounded starting point, and check the
supporting evidence shown alongside every prediction before relying on it. Add more
PDFs per category (50–100+) and re-run for more reliable results.

**A category I expected isn't showing up (e.g. `property`).**
Only folders under `data/raw/` that actually contain PDF files become categories. Add
real judgment PDFs to `data/raw/<new_category>/` and re-run the notebook top to
bottom.

## Dataset

Your uploaded archive: 39 real Indian court judgments across 4 categories.

| Category | Documents |
|---|---|
| cheque_bounce | 10 |
| consumer | 10 |
| family | 10 |
| motor_accident | 9 |

## Honest limitations

- 39 documents is enough to build and demonstrate every required module (CNN, LSTM,
  DRL, retrieval, explainability) but not enough for the neural components to
  generalize strongly. This is a property of dataset size, not implementation.
- The DRL strategy policy, trained on ~9–10 labeled cases per category, mostly learns
  a coarse per-category prior rather than a nuanced policy.
- Fonts (Fraunces / Inter / IBM Plex Mono) load from Google Fonts at runtime and need
  normal internet access in whatever browser opens the frontend; they fall back to
  system serif/sans-serif fonts if blocked, which still looks reasonable but loses
  some of the intended character.
- No pretrained embeddings or external legal corpora are downloaded — everything is
  learned from scratch on your uploaded documents only.
