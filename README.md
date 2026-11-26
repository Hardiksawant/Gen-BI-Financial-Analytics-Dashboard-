# Gen-BI Financial Analytics Dashboard

A Streamlit app for exploring a bank statement. It categorises each transaction with a small ML model, shows a dashboard, and lets you ask questions in plain English. The questions are answered by pandas code that an LLM writes and runs, and the app shows you that code.

## Why I built it

People with sensible questions about their money ("what did I spend on food in August?") don't want to write pandas, and a chatbot that reads a table and replies with a number can't be trusted to add things up. So the design rule here is: the LLM never does the arithmetic or the labelling. A classifier labels the transactions, pandas does the maths, and the LLM only turns the question into code.

## How it works

```text
CSV statement (Date, Transaction Details, Amount)
        |
        v
1. Categorise   clean text -> all-MiniLM-L6-v2 sentence embeddings -> logistic regression
                (one scikit-learn Pipeline, so training and uploads are cleaned the same way)
        |
        v
2. Dashboard    money in / out, spending by category, daily spending,
                ledger with per-row confidence (low-confidence rows flagged for review)
        |
        v
3. Ask          LangChain pandas agent (tool calling) writes and runs pandas code;
                every answer shows the code it ran and its output
```

## Classifier results

The labelled data is synthetic: 72 real merchant names across 6 categories (Transport, Dining, Entertainment, Groceries, Utilities, Income), each wrapped in typical statement noise such as `POS 4821`, `SQ *`, `PURCHASE AUTHORIZED ON 08/12`, store numbers and city names. `data/build_dataset.py` generates it.

The main test holds out **whole merchants**: 3 per category never appear in training, so the score reflects how the model does on merchants it hasn't seen.

| Model | Unseen merchants (18 merchants, 90 rows) | Random row split (72 rows) |
| --- | --- | --- |
| **Sentence embeddings + logistic regression** (used in the app) | **85.6%** | 100% |
| Sentence embeddings + XGBoost (my first design) | 28.9% | 91.7% |
| Character TF-IDF + logistic regression (baseline) | 17.8% | 100% |

What this showed me:

- **The random split is misleading.** Every model looks near-perfect when the test rows are just new variants of merchants it has already seen. Only the unseen-merchant test separates them.
- **XGBoost was the wrong classifier for this.** My first version used XGBoost on the embeddings. With 270 training rows and 384 embedding dimensions, the trees overfit and scored 29% on new merchants. Logistic regression on the same embeddings scored 86%, so I switched.
- **The embeddings are doing the real work.** TF-IDF only matches spelling, so it can't know that "HULU" is entertainment. The sentence model has seen these names before.
- **Most remaining errors are understandable.** All five "UBER TRIP" rows were labelled Dining, because "UBER EATS" is a Dining merchant in training. "MTA NYCT" (the New York subway) was mostly labelled Utilities. Transport is the weakest category, with 33% recall.

Run `python evaluate.py` to reproduce these numbers. It also prints a per-category report and every misclassified row, and writes them to `data/metrics.json`.

## Running it

```bash
git clone https://github.com/Hardiksawant/Gen-BI-Financial-Analytics-Dashboard-
cd Gen-BI-Financial-Analytics-Dashboard-
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python data/build_dataset.py   # optional: the CSVs are already in data/
python evaluate.py             # optional: re-run the evaluation
streamlit run app.py
```

In the app, click **Load sample statement** or upload your own CSV with `Date`, `Transaction Details` and `Amount` columns. Use negative amounts for money out. If every amount is positive, the app infers direction from the predicted category and tells you it did.

For the chat tab, paste an OpenAI API key in the sidebar. The key is held only in the Streamlit session.

Example questions for the sample statement:
- How much did I spend on dining, and what was the biggest single dining transaction?
- Which category had the most transactions?
- What was my net cash flow in the second half of August?
- Which transactions is the classifier least sure about?

## Limitations

- **Synthetic training data.** Real statements are messier, and accuracy on them will be lower than the numbers above.
- **Six fixed categories.** Anything else gets forced into one of them. The confidence column and the review flag are there to catch those cases.
- **The agent runs generated Python on your machine** (LangChain requires `allow_dangerous_code=True`). It works on a copy of the data, but there is no sandbox. Run it locally with data you are comfortable sending to OpenAI: column names and the first few rows go into the prompt.
- **The agent can still write the wrong query.** Pandas gets the arithmetic right, but a wrong filter gives a confidently wrong number. Showing the code is how you catch that.

## Next steps

- Let users correct a category in the ledger and retrain on their corrections.
- Run generated code in a sandbox.
- Read from a SQL database instead of a CSV.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit app: upload, dashboard, ledger, chat |
| `model.py` | Text cleaning, embedding transformer, classifier and baseline pipelines |
| `evaluate.py` | Unseen-merchant and random-split evaluation, writes `data/metrics.json` |
| `data/build_dataset.py` | Generates the labelled data and the sample statement |

Hardik Sawant, Dual Degree (B.Tech Engineering Physics, M.Tech Electrical Engineering), IIT Madras
