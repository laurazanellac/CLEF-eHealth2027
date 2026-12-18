# Evaluation

Systems are evaluated at three levels: token, entity and document. The metrics are the same in every language, and each language has its own leaderboard.

## Ranking

The ranking uses the **entity-level micro-F1** of the first run. The leaderboard shows:

| Column | Description |
|---|---|
| **Entity micro-F1** | F1-score at the entity level. **Ranking score** |
| Entity micro-Precision, Entity micro-Recall | Precision and recall at the entity level |
| Token micro-F1 | F1-score at the token level |
| Token Accuracy | Proportion of tokens with the right BIO tag, `O` included |
| Document Accuracy | Proportion of documents without any error |
| Detailed Type Accuracy (all gold) | Accuracy of the detailed types (French and German only), empty if your system doesn't predict them |
| Inference Runtime (s) | Duration of the first run, in seconds. Empty for a predictions file, which does not run on the platform |

Precision, recall and F1 are **micro-averaged**: the counts of all categories and documents are pooled.

## 1. Entity level

A predicted span is correct when:

- its category is the one of the reference span, **and**
- the two spans overlap with a Dice coefficient of at least **0.8**.

```
Dice = 2 × |intersection| / (|prediction| + |reference|)      (in characters)
```

**Example.** The reference is the German name `Heike Scheugraber`, at `[89, 106]` (17 characters).

| Prediction | Dice | Result |
|---|---|---|
| `NAME` `[89, 106]` | 1 | correct |
| `NAME` `[90, 106]` | 2 × 16 / (16 + 17) = 0.97 | correct |
| `NAME` `[89, 94]` (`Heike`) | 2 × 5 / (5 + 17) = 0.45 | wrong |
| `LOCATION` `[89, 106]` | 1 | wrong, the category differs |

Each reference span is matched at most once.

## 2. Token level

The text is split on whitespace. Each token gets a BIO tag: `B-` on the first token of a span, `I-` on the next ones, `O` elsewhere. With overlapping spans, a token can have several tags.

Precision, recall and F1 are computed on the `B-` and `I-` tags. `O` is not counted, since most tokens are outside any span.

```
Text         Werte Frau  Heike    Scheugraber
Reference    O     O     B-NAME   I-NAME
Prediction   O     O     B-NAME   O

Precision = 1/1     Recall = 1/2     F1 = 0.67
```

## 3. Document level

A document is correct when every reference span is found (same category, Dice ≥ 0.8) **and** nothing else is predicted. Document accuracy is the proportion of correct documents.

> **Reading it in Italian and English.** Most of these documents contain no PII, and such a document is correct when the system predicts nothing. On the development sets, a system that never predicts anything reaches about 0.75. Compare systems on this metric within a language, not across languages.

## Detailed types (optional)

In **French** and **German**, you can also predict `pii_type_detail`. It is evaluated separately and **never affects the ranking**.

The entities are matched first, as above. The detailed type is then compared on the matched entities. Two accuracies are reported:

| Metric | Computed over |
|---|---|
| **Detected entities** | the reference entities with a detailed type that your system found |
| **Total gold entities** | all the reference entities with a detailed type. Shown on the leaderboard |

A system that finds half of the entities and gives all of them the right detailed type scores 1.0 on the first and 0.5 on the second.

The **"Data"** page lists the categories concerned. In Italian and English the detailed type repeats the category, so it is not evaluated.

## Detailed report

Each submission gets a report with:

- the main metrics, and a summary of all runs with their mean and standard deviation;
- the precision, recall and F1-score of each category and each token label, with their macro, weighted and micro averages;
- the confusion matrices and the most frequent errors;
- the same for the detailed types, if you predict them.

Every label of the language is listed. Those that the evaluation set doesn't contain have no score and are left out of the averages. No per-document result is shown.
