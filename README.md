# VoiceIQ – Voice of Customer Intelligence Platform

Upload reviews, survey comments or support tickets in any format and get sentiment, aspect, emotion and intent
analysis, emerging-complaint detection, an AI investigation agent, complaint routing, competitor benchmarking
and impact tracking.

Designed and Developed by **Mohamed Riyaz S**

## Run locally (VS Code)
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501, click **Load sample** or upload CSV / TSV / TXT / XLSX / JSON / Parquet.
A demo file is in `data/sample_reviews.csv` (it contains a hidden "firmware 3.2 battery" incident for the agent to find).

## Deploy on Streamlit Community Cloud
1. Push this folder to GitHub.
2. share.streamlit.io → **New app** → select repo, branch `main`, main file `app.py` → **Deploy**.

## Your own data
Only a text column is required. Date, rating, product, brand/competitor, channel and region columns are auto-detected
and can be remapped in **Data mapping**. Dates enable emerging-issue detection and investigations; a brand column
enables competitor benchmarking. A `.txt` file with one review per line also works.

## Structure
- `app.py` – UI (navbar, 8 tabs, footer)
- `voc.py` – sentiment, aspects, emotion, intent, routing, topics (NMF), emerging detection, investigation, agent
- `samples.py` – demo data generator
- `.streamlit/config.toml` – theme

## Notes
Sentiment uses a transparent lexicon + rating blend, so it works offline with no API keys. Results are indicative
for English text. The action log (`data/action_log.json`) resets when Streamlit Cloud restarts; use a database for persistence.
