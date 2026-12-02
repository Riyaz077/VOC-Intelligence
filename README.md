# VoiceIQ — Voice of Customer Intelligence Platform

<p align="center">
  <strong>Turn Customer Feedback into Business Intelligence.</strong>
  <br />
  Transform reviews, survey responses, and support tickets into actionable customer insights.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Analytics-Customer%20Intelligence-7C3AED" />
  <img src="https://img.shields.io/badge/Status-Active-success" />
</p>

---

## Overview

**VoiceIQ** is an intelligent Voice of Customer (VoC) analytics platform designed to transform unstructured customer feedback into meaningful business intelligence. It combines sentiment analysis, aspect-level insights, emotion detection, intent classification, topic discovery, and emerging complaint detection in a unified analytical experience.

Going beyond conventional feedback analysis, VoiceIQ features an investigation agent that traces emerging issues, identifies affected products and customer segments, evaluates potential churn exposure, and generates structured resolution plans. With automated complaint routing, competitor benchmarking, customer intelligence chat, and action tracking, the platform helps organizations move from understanding customer feedback to taking measurable action.

## Key Features

### 1. Customer Intelligence Dashboard
- Customer feedback analytics and sentiment KPIs.
- Sentiment trend monitoring.
- Emerging complaint alerts.
- Automatically generated executive insights.

### 2. Aspect & Emotion Intelligence
- Aspect-based sentiment analysis.
- Product-level aspect comparisons.
- Aspect-by-product heatmap.
- Customer emotion and intent detection.
- Representative customer feedback.

### 3. Topic & Trend Discovery
- Emerging complaint detection using statistical analysis.
- Identification of rapidly increasing customer concerns.
- Topic discovery across negative feedback.
- Investigation of recurring complaint patterns.

### 4. Customer Journey & Competitor Benchmarking
- Sentiment analysis across customer journey stages.
- Brand-level competitor comparisons.
- Aspect-level benchmarking.
- Identification of customer experience gaps.

### 5. Investigation Agent
The platform's advanced investigation workflow:

- Confirms emerging complaint spikes.
- Identifies the onset date of issues.
- Extracts phrases associated with emerging complaints.
- Ranks affected products and customer segments.
- Evaluates potential churn exposure.
- Presents supporting customer feedback.
- Generates resolution plans with suggested owners and timelines.

### 6. Automated Complaint Routing
- Automatic complaint classification.
- Priority assignment: P1, P2, and P3.
- Suggested ownership by responsible teams.
- Exportable complaint routing reports.

### 7. Customer Intelligence Agent
An interactive conversational interface for exploring:
- Emerging customer issues.
- Complaint root causes.
- Competitor performance.
- Customer churn exposure.
- Product feedback and sentiment.
- Customer emotions and concerns.

### 8. Action Tracker
- Commit investigation recommendations.
- Track resolution actions.
- Refresh complaint metrics using updated feedback.
- Evaluate whether implemented fixes improved complaint rates.

---

## Platform Workflow

```text
Customer Feedback
       |
       v
Dataset Upload & Mapping
       |
       v
Data Processing & Analysis
       |
       v
Customer Intelligence
       |
       +------> Sentiment & Aspect Analysis
       |
       +------> Emotion & Intent Detection
       |
       +------> Topic & Trend Discovery
       |
       +------> Emerging Complaint Detection
       |
       v
Investigation Agent
       |
       v
Complaint Routing & Resolution Planning
       |
       v
Action Tracking & Impact Assessment
```

## Supported Data Formats

VoiceIQ supports multiple input formats:

| Format | Extension |
|---|---|
| CSV | `.csv` |
| TSV | `.tsv` |
| Text | `.txt` |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |
| Parquet | `.parquet` |

A text-only dataset is sufficient to begin the analysis. A `.txt` file can also contain one customer review per line.

## Dataset Requirements

Only a customer feedback text column is mandatory.

Additional fields are automatically detected where possible and can be adjusted through the **Data Mapping** section.

| Column | Purpose |
|---|---|
| Review / Feedback | Customer feedback text |
| Date | Sentiment trends and emerging issue detection |
| Rating | Rating-assisted sentiment analysis |
| Product | Product-level insights |
| Brand | Competitor benchmarking |
| Channel | Feedback channel analysis |
| Region | Geographic segmentation |

**Important:** Date information is required for time-based emerging complaint detection and investigation. A brand column is required for competitor benchmarking.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Application Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Sentiment Analysis | Lexicon-based analysis and rating blend |
| Topic Discovery | Non-negative Matrix Factorization (NMF) |
| Data Formats | CSV, TSV, TXT, XLSX, XLS, JSON, Parquet |

---

## Installation & Local Setup

### Prerequisites
- Python 3.x
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/Riyaz077/VOC-Intelligence.git
```

### 2. Navigate to the project directory

```bash
cd VOC-Intelligence
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows — Command Prompt / PowerShell**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch VoiceIQ

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

Load the sample dataset or upload your own customer feedback data to explore the platform.

---

## Demo Dataset

VoiceIQ includes a sample dataset located at:

```text
data/sample_reviews.csv
```

The sample data contains a deliberately embedded customer complaint incident involving **firmware 3.2 and battery performance**.

The Investigation Agent can be used to explore how an emerging issue is detected, traced to its onset, connected to affected Nimbus products, and investigated through supporting customer feedback.

---

## Deployment — Streamlit Community Cloud

Deploy VoiceIQ using Streamlit Community Cloud.

1. Push the project folder to your GitHub repository.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **New app**.
4. Connect your GitHub repository.
5. Select the `main` branch.
6. Set the main file path to `app.py`.
7. Click **Deploy**.

Ensure that `requirements.txt` and all application files are included in the repository.

---

## Project Structure

```text
VOC-Intelligence/
│
├── app.py
│
├── voc.py
│
├── samples.py
│
├── requirements.txt
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── sample_reviews.csv
│
└── README.md
```

| File | Description |
|---|---|
| `app.py` | Main application interface, navigation, analytical tabs, and footer |
| `voc.py` | Core VoC analysis engine, sentiment, aspects, emotions, topics, investigations, and routing |
| `samples.py` | Sample customer feedback data generator |
| `requirements.txt` | Python dependency list |
| `.streamlit/config.toml` | Application theme configuration |
| `data/sample_reviews.csv` | Demonstration dataset |

---

## Analytical Methodology & Considerations

- **Sentiment Analysis:** Uses a built-in English sentiment lexicon blended with customer ratings. It does not require external API keys.
- **Aspect & Emotion Analysis:** Extracts customer opinions, aspects, emotional signals, and intent from feedback.
- **Topic Discovery:** Uses NMF-based topic discovery to identify recurring themes in negative feedback.
- **Emerging Complaint Detection:** Applies statistical analysis to identify unusual increases in complaint activity.
- **Investigation:** Combines detected trends, extracted phrases, product and segment analysis, and supporting feedback to build structured investigations.
- **Impact Tracking:** Uses updated complaint data to assess changes after resolution actions.

### Limitations

- Sentiment classification is indicative rather than equivalent to human-reviewed sentiment labels.
- The built-in sentiment lexicon is primarily tuned for English-language feedback.
- Time-based investigations require usable date information.
- Competitor benchmarking requires brand information.
- Projected complaint reduction is a model-based estimate, not a guaranteed outcome.
- The Action Tracker uses a local JSON log at `data/action_log.json`. On Streamlit Community Cloud, this log may reset when the application restarts. Persistent production tracking would require a database or external storage.

---

## Future Enhancements

Potential directions for extending VoiceIQ include:

- LLM-powered investigation summaries.
- Multilingual customer feedback analysis.
- Advanced semantic topic discovery.
- Persistent cloud-based action tracking.
- Real-time feedback ingestion.
- Deeper customer churn prediction.
- Enterprise CRM and customer support integrations.

---

## Project Information

**Project:** VoiceIQ — Voice of Customer Intelligence Platform

**Category:** Artificial Intelligence | Customer Intelligence | Business Analytics | NLP

**Developer:** Mohamed Riyaz S

**Repository:** [VOC-Intelligence](https://github.com/Riyaz077/VOC-Intelligence)

**Framework:** Python & Streamlit

---

<p align="center">
  <strong>Designed and Developed by Mohamed Riyaz S</strong>
  <br />
  Turning Customer Voices into Business Intelligence.
</p>
