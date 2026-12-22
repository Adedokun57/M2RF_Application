# Primary M2RF workflow — v0.8.1

## The application's one primary classification task

The primary M2RF model has exactly three target classes and three user-facing outputs:

| Target class | Output |
|---|---|
| Truth | **Predicted Truth** |
| Intentional Lie | **Predicted Lie** |
| Uncertain / non-deliberate falsehood | **Predicted Uncertain** |

`motive_unresolved` is not a fourth class. It is an internal review status retained for audit and excluded from M2RF training.

## Training

Open **Model training & evaluation**. The primary M2RF class table appears at the top. Use **Train primary M2RF + four multiclass benchmarks**. The primary experiment uses the configured 17 FACS AUs and 18 LIWC fields. It compares Random Forest, RBF-SVM, XGBoost, CatBoost and LightGBM. The primary results table reports the three official classes only. Download the primary M2RF JSON report separately.

The four multiclass benchmark comparators (SVM, XGBoost, CatBoost and LightGBM), together with binary and factual evidence-status models, remain inside **Optional benchmark comparators and supporting predictions — not primary M2RF outputs**. Those experiments can be run for supplementary analysis, but their labels and metrics must never be merged into the primary M2RF results.

## Prediction

Open **Primary M2RF prediction**. The page lists only the primary M2RF Random Forest model at the top. Select a statement with stored features and run prediction. The output must be one of:

- Predicted Truth
- Predicted Lie
- Predicted Uncertain

A low score-separation warning is a caution only. It does not create a new class and does not replace the predicted label.

The four multiclass benchmark comparators (SVM, XGBoost, CatBoost and LightGBM), plus optional binary and factual evidence-status models, are available only inside the collapsed **Optional benchmark comparators and supporting predictions — not primary M2RF outputs** expander.

## Internal evidence and motive review

Reviewers record factual evidence status separately from motive. Verified falsehood is necessary for Intentional Lie and Uncertain labels, but it is not sufficient. Intentional Lie requires separate evidence supporting deliberate intent. Uncertain requires separate evidence supporting a non-deliberate error. If motive cannot be established, retain `motive_unresolved` and exclude the statement from M2RF supervised training.

## Reports

The primary report contains the M2RF target definition, the three official class-level results and the five-algorithm benchmark. The statement evidence export joins only primary M2RF predictions. Separate downloads contain the four benchmark comparator predictions and the binary/evidence-status supporting prediction history.

## Scientific boundary

M2RF predictions are exploratory statistical outputs. They do not establish intent, honesty, credibility, guilt or deception in an individual. Facial and linguistic measurements are predictors, not evidence of motive.
