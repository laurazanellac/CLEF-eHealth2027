# Data

## Training and development data

The training and development sets are on Hugging Face:

| Language | Dataset | Train | Dev | Documents |
|---|---|---:|---:|---|
| French | [PARHAF-de_identification-FR](https://huggingface.co/datasets/CLEF-eHealth/PARHAF-de_identification-FR) | 408 | 101 | Clinical reports written by physicians about fictitious patients |
| Italian | [eCREAM-de_identification-IT](https://huggingface.co/datasets/CLEF-eHealth/eCREAM-de_identification-IT) | 514 | 198 | Emergency department notes |
| English | [eCREAM-de_identification-EN](https://huggingface.co/datasets/CLEF-eHealth/eCREAM-de_identification-EN) | 514 | 198 | Translation of the Italian notes |
| German | [GraSCCo-de_identification-DE](https://huggingface.co/datasets/CLEF-eHealth/GraSCCo-de_identification-DE) | 50 | 13 | Synthetic discharge letters. The test set consists of real GeMTeX documents |

Each dataset has its own origin, license and annotation guidelines, described in its data card.

## Format

Every dataset has the same format. A document has three fields:

| Field | Description |
|---|---|
| `id` | Name of the document |
| `text` | Text of the document |
| `spans` | List of the PII spans |

and a span has five:

| Field | Description |
|---|---|
| `pii_type_category` | PII category |
| `pii_type_detail` | Detailed type. It is empty when the category has none |
| `begin`, `end` | Character offsets in `text`, from 0, `end` excluded |
| `text` | The mention, equal to `text[begin:end]` |

Spans can **overlap**, and a document can have **no span** at all. This is the case of most documents in the Italian and English data.

During the evaluation, your system receives the names and the texts of the documents. The annotations are not accessible.

## Categories

The categories differ from one dataset to another. Use the ones of the language you submit to: any other is ignored, with a warning in the log.

### French

| Category | Detailed types evaluated |
|---|---|
| `FIRST_NAME`, `LAST_NAME` | `PATIENT`, `CARER`, `OTHER` |
| `ADDRESS`, `CITY`, `COUNTRY`, `ZIPCODE` | `PATIENT`, `HOSPITAL`, `OTHER` |
| `PHONE_NUMBER`, `EMAIL_ADDRESS` | `PATIENT`, `HOSPITAL`, `CARER`, `OTHER` |
| `IDENTIFYING_CODE` | `IEP`, `INS`, `NIA`, `NIPOUIPP`, `NIR`, `NSS`, `OTHER` |
| `IDENTIFYING_DATE`, `UNIDENTIFYING_DATE`, `PATIENT_BIRTHDATE`, `PATIENT_NATIONALITY`, `PATIENT_SOCIAL_IDENTITY`, `FAMILY_STATUS`, `URL` | – |

In French, the detailed type is the **role** of the person or place mentioned.

### German

| Category | Detailed types evaluated |
|---|---|
| `NAME` | `NAME_PATIENT`, `NAME_DOCTOR`, `NAME_RELATIVE`, `NAME_EXT`, `NAME_TITLE`, `NAME_USERNAME` |
| `DATE` | `DATE`, `DATE_BIRTH` |
| `LOCATION` | `LOCATION_HOSPITAL`, `LOCATION_ORGANIZATION`, `LOCATION_STREET`, `LOCATION_ZIP`, `LOCATION_CITY`, `LOCATION_COUNTRY` |
| `CONTACT` | `CONTACT_PHONE`, `CONTACT_FAX`, `CONTACT_EMAIL` |
| `ID`, `AGE`, `PROFESSION` | – |

### Italian and English

| Italian | English |
|---|---|
| `NOME_PERSONA` | `NAME` |
| `PARENTE` | `FAMILY_MEMBER` |
| `DATA` | `DATE` |
| `LUOGO` | `LOCATION` |
| `ORGANIZZAZIONE` | `HEALTHCARE_ORGANISATION` |
| `NUM_TELEFONO` | `PHONE_NUMBER` |
| `MAIL` | `EMAIL_ADDRESS` |

In these two datasets the detailed type repeats the category, so it is not evaluated.
