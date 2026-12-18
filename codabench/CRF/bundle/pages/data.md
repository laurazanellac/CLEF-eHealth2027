# Data

## Training and development data

The training and development sets are on Hugging Face:

| Language | Dataset | Train | Dev | Documents |
|---|---|---:|---:|---|
| French | [PARHAF-CRF_filling-FR](https://huggingface.co/datasets/CLEF-eHealth/PARHAF-CRF_filling-FR) | 85 | 23 | Oncology reports written by physicians about fictitious patients |
| Italian | [eCREAM-CRF_filling-IT](https://huggingface.co/datasets/CLEF-eHealth/eCREAM-CRF_filling-IT) | 514 | 198 | Emergency department notes |
| English | [eCREAM-CRF_filling-EN](https://huggingface.co/datasets/CLEF-eHealth/eCREAM-CRF_filling-EN) | 514 | 198 | Translation of the Italian notes |
| German | [GraSCCo-CRF_filling-DE](https://huggingface.co/datasets/CLEF-eHealth/GraSCCo-CRF_filling-DE) | 50 | 13 | Synthetic discharge letters. The test set consists of real GeMTeX documents |

Each dataset has its own origin, license and annotation guidelines, described in its data card.

## Format

Every dataset has the same format. A document has three fields:

| Field | Description |
|---|---|
| `id` | Name of the document |
| `text` | Text of the document |
| `crf` | The filled CRF: for each group of items, the list of its entries |

and an entry has three:

| Field | Description |
|---|---|
| `item` | Name of the item |
| `value` | Value of the item |
| `supporting_text` | Passage of the document that supports the value. Annotated in French only, empty in the other languages |

During the evaluation, your system receives the names and the texts of the documents. The annotations are not accessible.

## Items and values

### French

The CRF has one group, `crf_item`, with one item, `response to treatment`. Its value is one of six classes, based on the RECIST criteria:

| Value | Meaning |
|---|---|
| `ReponseComplete` | Complete response: all detectable disease has disappeared |
| `ReponsePartielle` | Partial response: the tumor burden or the markers have decreased significantly |
| `MaladieStable` | Stable disease: no progression, and not enough improvement to count as a response |
| `MaladieProgressive` | Progressive disease: relapse or worsening |
| `NonDetermine` | A response is mentioned, but it is too unclear to choose one of the values above |
| `NonApplicable` | The document mentions no response to treatment |

Every document has exactly one class. When several passages support it, the item is repeated: one entry per passage, all with the same value.

### Italian and English

| Group | Item | Valid values |
|---|---|---|
| `clinical exam` | `Body temperature` | a number, `hyperthermic`, `normothermic`, `hypothermic` |
| `clinical exam` | `Heart Rate` | a number, `bradicardic`, `normocardic`, `tachycardic` |
| `clinical exam` | `Respiratory Rate` | a number, `bradypnoic`, `eupnoic`, `tachypnoic` |
| `clinical exam` | `Level of autonomy (mobility)` | `walking independently`, `walking with auxiliary aids`, `walking with physical assistance`, `bedridden` |
| `clinical exam` | `Level of consciousness (GCS+AVPU)` | a number, `A`, `V`, `P`, `U` |
| `history` | `History of drug allergy` | `y`, `n` |
| `history` | `Antihypertensive therapy` | `y`, `n` |
| `labresults` | `SpO2 in AA` | a number, `positive`, `negative` |
| `imagresults` | `Brain CT scan, any abnormality` | `y`, `n` |

The value is `unknown` when the document gives no information about the item. The item names are in English in both languages.

### German

| Group | Items |
|---|---|
| `symptom` | `headache`, `vertigo or dizziness`, `syncope` |
| `diagnosis` | `stroke`, `transient ischemic attack`, `atrial fibrillation`, `hypertension`, `diabetes mellitus`, `dyslipidemia`, `multiple sclerosis`, `infection` |
| `diagnostics` | `cranial MRI`, `cranial CT`, `neurovascular ultrasound`, `lumbar puncture / CSF`, `ECG`, `echocardiography`, `nerve conduction / EMG`, `EEG` |

The value is `yes` or `no`, and `not available` when the document gives no information about the item.
