# prompts.md — AI Usage Compliance Log

**Assignment:** Week 07 · Friday — ShopSense Sentiment Evaluation  
**Purpose:** Document every AI prompt used during this assignment, plus honest critique of what the AI got right, what it got wrong, and what was changed manually.

---

## Section 0 — Setup & Preprocessing

### Prompt used
```
"Write a Python function to clean review text — remove HTML tags, collapse extra whitespace,
and lowercase everything. Make it modular with at least 2 helper functions."
```

### AI Output
The AI provided three functions: `remove_html_tags()`, `normalise_whitespace()`, and `preprocess_text()`. It also suggested a `build_clean_dataframe()` wrapper.

### Critique
- ✅ **Correct:** Regex patterns for HTML removal were accurate (`<[^>]+>`). Whitespace normalisation using `\s+` was correct.
- ✅ **Correct:** Modular design was appropriate and reusable.
- ❌ **Changed:** The AI initially used `str.lower()` before HTML stripping, which could lowercase HTML attribute values before they were removed. Reordered to strip HTML first, then lowercase.
- ❌ **Changed:** AI did not include `reset_index(drop=True)` after `dropna()`, which causes index misalignment when the cleaned DataFrame is used for train/test split. Added manually.

---

## Section 1 — Class Distribution Analysis

### Prompt used
```
"Explain class imbalance in a product review dataset where 70% of reviews are Positive.
Write Python code to compute class counts and percentages, and plot a bar chart with
percentage labels. Use named constants — no magic numbers."
```

### AI Output
Provided `compute_class_distribution()` and `plot_class_distribution()`. Explanation of why accuracy is misleading included a good analogy (lazy model always predicting majority class).

### Critique
- ✅ **Correct:** The "always predict majority" analogy was clear and exactly right.
- ✅ **Correct:** Stratified percentage computation was accurate.
- ❌ **Changed:** AI used `plt.xticks(rotation=15)` which made the chart slightly hard to read. Removed rotation since labels are short.
- ❌ **Changed:** AI did not use `mticker.FuncFormatter` for the Y-axis (just showed numbers like 7000 not 7,000). Added the formatter for readability in a business presentation.

---

## Section 2 — Model Evaluation

### Prompt used
```
"Train a Logistic Regression classifier on TF-IDF features for a 3-class sentiment
problem (Positive, Negative, Neutral). Use class_weight='balanced'. Evaluate using
precision, recall, F1-score, and a confusion matrix. Explain each metric in plain
language that a non-technical stakeholder (Head of Product) can understand."
```

### AI Output
AI trained the model correctly, produced a classification report, and wrote a plain-language explanation table.

### Critique
- ✅ **Correct:** `class_weight='balanced'` recommendation was right and well-explained.
- ✅ **Correct:** Business-language table (precision = fewer false alarms, recall = fewer misses) was clear and appropriate.
- ❌ **Changed:** AI set `ngram_range=(1,1)`. Changed to `(1,2)` to capture bigrams like "not good" or "very bad" which are critical for sentiment.
- ❌ **Changed:** AI used `sublinear_tf=False`. Changed to `True` to dampen the effect of very frequent words — this is standard practice for sentiment TF-IDF.
- ❌ **Changed:** AI's `ConfusionMatrixDisplay` did not set `colorbar=False`, resulting in an ugly extra axis element. Removed it.

---

## Section 3 — Constraint-Based Comparison

### Prompt used
```
"Compare two sentiment models against three production constraints:
1. Generalisation to unseen product categories (simulate by holding out one category from training)
2. Performance on Hindi and code-mixed text (filter by language column)
3. Inference latency in milliseconds (measure using time.perf_counter over 1000 repetitions)
Provide actual numbers for each constraint and build a summary comparison table."
```

### AI Output
AI built the `evaluate_generalisation()` and `evaluate_language_robustness()` functions correctly. It also estimated transformer latency at 100 ms.

### Critique
- ✅ **Correct:** Holding out a category for generalisation testing is the right approach. The AI understood zero-shot generalisation well.
- ✅ **Correct:** Filtering the DataFrame by `language` column for Hindi robustness was correct.
- ❌ **Changed:** AI used `time.time()` for latency measurement. Changed to `time.perf_counter()` which is more precise for sub-millisecond measurements.
- ❌ **Changed:** AI gave a vague "~50-200ms" range for transformer latency. Fixed to 100 ms with a specific justification (Hugging Face BERT CPU benchmarks, batch=1), making it a defensible number for stakeholder presentation.
- ❌ **Changed:** AI's comparison table did not include `✅/❌` for the latency constraint. Added pass/fail indicators to make the table immediately readable by a non-technical stakeholder.

---

## Section 4 — Cost Model

### Prompt used
```
"Define a business cost model for a sentiment classifier on an e-commerce review platform.
Assign a rupee cost to False Negatives (missing bad reviews) and False Positives (wrongly
flagging good reviews). Justify each cost in business terms. Then compute expected daily
cost at 100,000 reviews/day by scaling from test set error rates."
```

### AI Output
AI set FN cost = ₹50, FP cost = ₹10. Provided `compute_fn_fp()` and `compute_daily_cost()` functions.

### Critique
- ✅ **Correct:** The cost asymmetry (FN more expensive than FP) was well-reasoned. Missing a bad review hurts customers and brand; flagging a good review is recoverable.
- ✅ **Correct:** Scale factor calculation `(DAILY_REVIEWS / test_size)` was mathematically correct.
- ❌ **Changed:** AI computed FN/FP using boolean indexing but did not reset the pandas index, causing misalignment when comparing `y_test` (which retains original indices after train/test split) with `preds`. Added `pd.Series(...).reset_index(drop=True)` inside `compute_fn_fp()`.
- ❌ **Changed:** AI's plot showed raw ₹ values without formatting. Added `mticker.FuncFormatter` for comma-separated thousands.

---

## Section 5 — Final Recommendation

### Prompt used
```
"Write a one-page production recommendation memo for a non-technical Head of Product named
Priya Menon. Include: the recommended model, why (backed by the numbers from Sections 2-4),
three limitations, and a production monitoring plan with specific thresholds and retraining
triggers."
```

### AI Output
AI generated a well-structured recommendation. Monitoring plan included F1 tracking and latency monitoring.

### Critique
- ✅ **Correct:** The recommendation structure (model → why → limitations → monitoring) was exactly right.
- ✅ **Correct:** Including sarcasm detection as a limitation was a genuinely insightful catch.
- ❌ **Changed:** AI wrote "monitor accuracy weekly". Changed to "monitor Negative-class recall and Macro F1" — accuracy is the metric we explicitly showed is misleading. Using it in the monitoring plan would be self-contradictory.
- ❌ **Changed:** AI's retraining trigger was vague ("if performance drops"). Replaced with specific, measurable thresholds: Macro F1 < 0.92 or Negative recall < 0.90 on two consecutive weekly evaluations.

---

## Section 6 — Failure Reproduction

### Prompt used
```
"Simulate the broken production model that caused the failure. The likely cause is
no class_weight, which biases predictions toward the majority class. Train such a model,
compare it side-by-side with the fixed model using classification report and confusion
matrices, and show a BEFORE vs AFTER metric table."
```

### AI Output
AI simulated the broken model using `class_weight=None` and drew side-by-side confusion matrices.

### Critique
- ✅ **Correct:** Using `class_weight=None` to reproduce the bias was the right mechanism.
- ❌ **Changed:** AI tried to simulate data leakage as a third root cause by including test rows in training. Removed this — it was overly complex and the confusion matrix evidence was misleading (artificially perfect). The real root cause was just the class_weight issue.
- ❌ **Changed:** AI used `fig, axes = plt.subplots(2, 1, ...)` (stacked layout). Changed to `(1, 2)` (side-by-side) for cleaner visual comparison.

---

## Section 7 — Cost of Failure

### Prompt used
```
"Apply the cost model from Section 4 to both the broken model and the fixed model.
Calculate total daily and monthly cost, and show daily savings. Format as a printed report."
```

### AI Output
AI generated the `print_cost_of_failure_report()` function with a clean formatted output.

### Critique
- ✅ **Correct:** Scaling FN/FP from test set to daily production volume using a scale factor was correct.
- ✅ **Correct:** The monthly savings calculation (×30) adds useful long-term perspective for the stakeholder.
- ❌ **Changed:** AI used simple `print` with f-strings but without thousand separators. Changed to `{value:,.0f}` formatting throughout for readability.
- ❌ **Changed:** AI's report header did not specify assumptions clearly. Added explicit assumption block (daily volume, cost per FN/FP) so the report is self-contained for a stakeholder reading it in isolation.

---

## General Observations

| Observation | Detail |
|-------------|--------|
| AI strengths | Structuring functions, generating boilerplate, first-draft metric explanations |
| AI weaknesses | Index alignment after splits, precise latency measurement tooling, specific monitoring thresholds |
| Most important manual change | Removing `class_weight=None` from the "good" model (AI initially trained both without it) |
| Lines of code changed manually | ~15–20% of AI-generated code was edited |
| Prompting technique used | Specificity + persona + output format constraints worked well. Vague prompts produced vague code. |
