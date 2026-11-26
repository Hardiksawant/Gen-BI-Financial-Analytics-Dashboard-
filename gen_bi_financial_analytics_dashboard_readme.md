# Gen-BI Financial Analytics Dashboard

An end-to-end conversational Business Intelligence (BI) web application built with **Streamlit**, **LangChain**, **BERT**, and **XGBoost**. It enables users to enrich noisy banking transaction logs and query, analyze, and visualize corporate financial datasets in plain English—without relying on error-prone LLM mental arithmetic.

---

## Why This Project Exists

Exploring corporate financial data and transaction histories usually forces a trade-off between **rigidity** and **reliability**:

* **Traditional BI Dashboards** are accurate but static—every ad-hoc follow-up question requires manual spreadsheet slicing or engineering updates.
* **Prompt-Only LLM Chatbots** offer natural-language flexibility, but feeding raw financial tables directly into a prompt is slow, token-heavy, and prone to silent arithmetic hallucinations.

**Gen-BI Financial Analytics Dashboard** bridges this gap with a two-stage hybrid architecture: lightweight ML models handle high-volume semantic categorization deterministically, while an LLM agent translates user intent into executable Python/Pandas code for verified calculations and interactive charts.

---

## System Architecture

```text
Raw Financial / Banking Data (CSV / DataFrame)
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Semantic Enrichment Pipeline (Scikit-Learn)       │
│  • Custom Transformer extracts BERT Sentence Embeddings     │
│  • XGBoost Classifier categorizes transactions (90% Acc.)   │
└─────────────────────────────────────────────────────────────┘
                     │
                     ▼
           Enriched Financial Schema
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Conversational Execution (Streamlit + LangChain)  │
│  • User asks natural-language question in chat UI           │
│  • LangChain Pandas Agent inspects schema & writes Python   │
│  • Deterministic Pandas/Plotly execution returns insights   │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

1. **Custom BERT + XGBoost Transaction Classifier (90% Accuracy)**
   * Banking transaction strings are terse, noisy, and abbreviated, causing keyword rules to break on unseen merchants.
   * Built a custom `scikit-learn` transformer (`BaseEstimator` / `TransformerMixin`) using pretrained **BERT sentence embeddings** to map transaction descriptions into dense semantic representations.
   * Trained an **XGBoost** classifier on top of those embeddings + transaction metadata, reaching **90% classification accuracy** while keeping preprocessing modular and leakage-free.

2. **LangChain Pandas Agent for Natural-Language Querying**
   * Grounded on the enriched DataFrame's column schema and data types rather than raw unparsed text.
   * Translates open-ended user prompts into executable Python and Pandas aggregations, computes exact answers directly over the dataset, and renders interactive **Plotly** visualizations inside **Streamlit**.

3. **Hallucination Mitigation & Efficiency by Design**
   * **Deterministic Math:** All sums, averages, filters, and growth rates are computed by Python/Pandas execution rather than autoregressive token prediction.
   * **Right-Sized Inference:** Bulk row-level classification runs locally via BERT + XGBoost instead of making expensive per-row LLM API calls.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & App Runtime** | Python, Streamlit |
| **Conversational Agent & LLM** | LangChain (`Pandas DataFrame Agent`), OpenAI / LLM API |
| **NLP & ML Modeling** | PyTorch, Hugging Face Transformers (BERT), Scikit-learn, XGBoost |
| **Data Processing & Visualization** | Pandas, NumPy, Plotly |

---

## Getting Started

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd gen-bi-financial-dashboard
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the project root (never commit your `.env` file to version control):
```env
OPENAI_API_KEY=your_api_key_here
```

### 4. Launch the Streamlit App
```bash
streamlit run app.py
```

---

## Example Natural-Language Prompts

Once your dataset is uploaded or loaded in the dashboard, try asking:

* *"Break down total outflows by predicted transaction category over the last quarter and plot a bar chart."*
* *"Which top 5 expense categories grew fastest month-over-month?"*
* *"Flag any single transactions that exceed 3 standard deviations from the category average."*
* *"Compare net cash inflow vs. outflow across business units in a monthly time-series chart."*

---

## Screenshots

> *Tip: Add 2–3 screenshots of your Streamlit chat interface, transaction categorization table, and generated Plotly charts in an `assets/` folder and link them here.*

---

## Future Roadmap

* **Sandboxed Execution:** Isolate LLM-generated Python code execution inside ephemeral Docker/microVM sandboxes with strict AST allowlists for multi-tenant enterprise deployment.
* **Live Database & API Connectors:** Extend beyond flat files to read-only SQL warehouses and real-time financial APIs using typed function calling.
* **Observability & Latency Telemetry:** Log prompt-to-code generation latency, execution error rates, and follow-up turns to continuously tune system prompts and routing.

---

## Author

**Hardik Sawant**  
Dual Degree (B.Tech in Engineering Physics & M.Tech in Electrical Engineering), IIT Madras