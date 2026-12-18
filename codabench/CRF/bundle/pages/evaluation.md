# Evaluation

Systems are evaluated on the **values** they give to the items of the CRF. Each language has its own leaderboard.

## Ranking

The ranking uses the **micro-F1** of the first run. The metrics are the same in every language, and the leaderboard shows:

| Column | Description |
|---|---|
| **Micro-F1 (classification)** | F1-score over all the items of all the documents. **Ranking score** |
| Micro-Precision, Micro-Recall (classification) | Precision and recall, with the same pooled counts |
| Accuracy (classification) | Proportion of right values among the items counted |
| Joint Token F1, Token F1, Token IoU, Accuracy, Exact Match (span detection) | Justification, optional. French only, empty if your system gives none |
| Inference Runtime (s) | Duration of the first run, in seconds. Empty for a predictions file, which does not run on the platform |

## Italian, English and German

### What is counted

Most items have no information in the text (`unknown` in Italian and English, `not available` in German). When the reference **and** your system both say so, the item is **not counted**. Every other item is:

| Reference | Prediction | Result |
|---|---|---|
| `yes` | `yes` | right |
| `yes` | `no` | wrong value: lowers precision and recall |
| `yes` | `not available` | missed value: lowers recall |
| `not available` | `yes` | false positive: lowers precision |
| `not available` | `not available` | not counted |

An item that you leave out, or an empty value, means "no information".

### Micro-F1

The counts of all items and all documents are pooled:

```
Precision = right values / items filled by the system
Recall    = right values / items filled by the reference
Micro-F1  = 2 × right values / (items filled by the system + items filled by the reference)
```

With one document for each line of the table above, the system fills 3 items, the reference fills 3, and 1 value is right: precision = recall = micro-F1 = 1/3.

### Accuracy

The proportion of right values among the items counted. In the example above, 1 of the 4 counted items is right: accuracy = 1/4.

### When two values are the same

- Upper and lower case don't matter.
- Numbers are compared as numbers: `37`, `37.0` and `37,0` are the same. Nothing else is tolerated: `37.1` is not `37`.
- In Italian and English, `yes` and `no` are accepted for `y` and `n`.
- A number and a description are different values: `80` is wrong when the reference is `normocardic`.
- A value that is not in the list of the item is wrong.

If you give several values for an item, only the first one is evaluated.

## French

The French CRF has one item, and every document has a value for it. All documents are counted, including the `NonApplicable` ones.

There is exactly one class per document, so micro-F1, micro-precision, micro-recall and accuracy all have the same value: the proportion of documents with the right class.

The class must be written exactly as in the dataset.

### Justification (optional)

You can also give the passage that supports the class, in `supporting_text`. It is evaluated separately and **never affects the ranking**. If your system gives none, these scores are left empty.

The passages of a document are joined, then the words of the prediction and of the reference are compared, in lower case and whatever their order:

| Metric | Definition |
|---|---|
| **Token F1** | F1-score over the words, with the counts of all documents pooled |
| **Token IoU** | Words in common / words in either passage, on the same counts |
| **Accuracy** | Proportion of documents whose passage has exactly the words of the reference. A document without passage is right when you give none |
| **Exact Match** | The same, over the documents that have a passage |
| **Joint Token F1** | Token F1 of each document, set to 0 when its class is wrong, averaged over the documents. A document without passage has 1 when the class is right and you give none |

**Example.** The reference is `réponse partielle avec diminution de 37% de la lésion` and the prediction `diminution de 37% de la lésion`. All 6 predicted words are right and 3 words are missing: precision = 1, recall = 6/9, F1 = 0.80.

## Detailed report

Each submission gets a report with:

- the main metrics, and a summary of all runs with their mean and standard deviation;
- the precision, recall and F1-score of each item and of each value, with their macro, weighted and micro averages;
- the confusion matrix of each item;
- the most frequent errors;
- the justification scores, in French.

No per-document result is shown.
