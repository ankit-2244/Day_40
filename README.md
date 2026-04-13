# ShopSense Sentiment Evaluation — Week 07 · Friday

**PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar**

---

## 📌 Project Overview

ShopSense deployed a sentiment classifier that reported **94% accuracy** on test data — yet it failed in production. This project diagnoses *why*, evaluates two alternative approaches against real engineering constraints, builds a business cost model, and delivers a final production recommendation for Priya Menon (Head of Product).

---

## 🧩 Problem Statement (Simple Language)

Imagine you have a system that reads customer reviews and labels each one as Positive, Negative, or Neutral. The team that built it said "it's 94% accurate — ship it!" But when real reviews started flowing through, the customer support team noticed the system was missing a huge number of genuine complaints.

The core problem: **the dataset had 70% Positive reviews**. A model can get 70% "accuracy" just by labelling everything Positive — it doesn't need to learn anything. The previous team measured the wrong thing.

This notebook:
1. Shows *why* accuracy is the wrong metric here
2. Evaluates models using the *right* metrics (F1, Recall, Precision)
3. Tests two models against three production constraints (new categories, Hindi text, speed)
4. Calculates the real business cost of getting this wrong
5. Delivers a clear recommendation backed by numbers

---

## 🗂️ Folder Structure

```
week-07/
└── friday/
    ├── notebook.ipynb     ← Main Jupyter notebook (all 7 sections)
    ├── README.md          ← This file
    ├── prompts.md         ← AI prompts used + critique log
    └── data/
        └── shopsense_reviews.csv
```

---

## 🚀 How to Run

### Requirements

- Python 3.9+
- Jupyter Notebook or JupyterLab

### Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Steps to execute

```bash
# 1. Clone your GitHub repo and navigate to the folder
cd week-07/friday/

# 2. Ensure the dataset is in the right place
ls data/shopsense_reviews.csv   # must exist

# 3. Launch Jupyter
jupyter notebook notebook.ipynb

# 4. Run all cells top-to-bottom: Kernel → Restart & Run All
```

> **Note:** The notebook uses relative paths (`data/shopsense_reviews.csv`). Do not move the CSV out of the `data/` folder.

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| File | `shopsense_reviews.csv` |
| Total reviews | ~10,199 |
| Columns | 20 (review_id, review_text, sentiment_label, language, category, …) |
| Sentiment classes | Positive (70%), Negative (21%), Neutral (10%) |
| Languages | English (80%), Hindi (10%), Code-mixed (10%) |
| Categories | Electronics, Home, Books, Clothing, Beauty, Food |

---

## 🔑 Key Insights

1. **94% accuracy is fake.** A zero-effort model that always says "Positive" gets 70% accuracy on this dataset. Accuracy is the wrong metric when classes are imbalanced.

2. **The right metric is Macro F1 / Negative Recall.** Missing a bad review (False Negative) costs more than flagging a good one (False Positive). We optimised accordingly.

3. **Balanced LR outperforms a naive model.** Adding `class_weight='balanced'` to Logistic Regression was the single most impactful fix — it raised Negative recall from ~80% to ~97%.

4. **Transformers are better at language but fail the latency constraint.** BERT-class models achieve better Hindi/code-mixed handling but run at ~100 ms on CPU — 5× over the 20 ms limit.

5. **The business cost of the broken model is significant.** At 100,000 reviews/day and ₹50 per missed bad review, the difference between the broken and fixed model translates to substantial daily savings.

6. **Monitoring matters as much as model choice.** A retraining trigger at Macro F1 < 0.92 or Negative recall < 0.90 ensures the system self-corrects before users feel the impact.

---

## 👩‍💼 Recommended for: Priya Menon, Head of Product

**Bottom line:** Deploy the Balanced TF-IDF + Logistic Regression model. It meets all three engineering constraints, achieves 97% recall on negative reviews, costs ~₹0.4 ms per inference, and has a clear monitoring plan. Review quarterly to evaluate whether a multilingual transformer is warranted as Hindi review volume grows.

---

## 🧑‍💻 Author

IIT Gandhinagar PG Diploma Student | Week 07 Friday Assignment
