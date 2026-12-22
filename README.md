# Bayan — Bilingual Citizen-Feedback NLP Service

**SDAIA Academy | SDA-AIE-211 — Natural Language Processing with Transformers | Final Project**

**Team:** _Name 1, Name 2, Name 3, Name 4_

---

## 1. Project Overview

Bayan is an NLP service that reads citizen feedback messages written in **Arabic (MSA and dialects) and English** and turns each message into a **structured case**. For every message, the service:

1. Masks personal data (phone numbers, national IDs, e-mails).
2. Cleans and normalises the text.
3. Classifies the **topic** (8 service categories) and the **sentiment**.
4. Extracts **entities**: people, locations and services.
5. Retrieves **similar past cases** and their resolutions.
6. Answers questions from the service documents (**extractive QA**).

**Extension:** _TODO — e.g. a dialect router that sends Gulf messages to the Arabic model that performed best on dialects._

## 2. Problem Description

Government services receive thousands of free-text messages a day, in two languages and several dialects, full of noise (emojis, elongation, typos) and personal data. Reading and routing them by hand is slow and inconsistent.

- **Problem:** unstructured Arabic/English messages must become structured, routable cases.
- **Purpose:** automatic classification, sentiment detection, entity extraction and similar-case retrieval.
- **Expected output:** for each message, one response with its topic, sentiment, extracted entities and the most similar previous cases.

**Example**

Input:
```
انقطعت الكهرباء في حي النرجس من الصباح 😡 جوالي 0551234567
```
Output:
```json
{
  "clean_text": "انقطعت الكهرباء في حي النرجس من الصباح 😡 جوالي [PHONE]",
  "topic": "outage",
  "sentiment": "negative",
  "entities": [{"text": "الكهرباء", "type": "SERVICE"}, {"text": "النرجس", "type": "LOCATION"}],
  "similar_cases": ["CASE.....", "CASE....."]
}
```

## 3. Dataset & Model Used

### Dataset
All data is **synthetic teaching data** provided by SDAIA Academy; no real citizen records are used.

| File | Content | Used for |
|---|---|---|
| `bayan_feedback.csv` | 12,000 messages (6,000 ar / 6,000 en), topic + sentiment labels | Preprocessing, classification |
| `pii_test_set.csv` | 60 PII cases (phone, national ID, e-mail) | PII masking test |
| `bayan_ner_4000.csv` | 4,000 sentences with BIO tags (PERSON, LOCATION, SERVICE) | NER |
| `bayan_service_docs.csv` | 8 service documents | QA |
| `bayan_qa_600.jsonl` | 600 SQuAD-2-style questions (510 answerable, 90 unanswerable) | QA |
| `bayan_cases.csv` | 20,000 past cases with resolutions | Similar-case search |
| `bayan_queries.jsonl` | 150 judged search queries | Search evaluation |

The data is split into **70% training, 15% validation and 15% test** with a fixed random seed. The validation set is used for model choices; the test set is used only once, for the final comparison.

### Models

| Task | Model | Why |
|---|---|---|
| Baseline (topic + sentiment) | TF-IDF + LinearSVC | Fast, strong reference point |
| Topic + sentiment classifiers | `bert-base-multilingual-cased` (fine-tuned) | Supports Arabic and English in one model |
| Dialect-aware topic classifier | Same model, trained with extra Gulf examples | Tests whether more Gulf data helps Gulf messages |
| NER | `Davlan/xlm-roberta-base-ner-hrl` (pretrained) | Multilingual people / location / organisation extraction |
| Search embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + FAISS | Fast multilingual similarity search |
| Re-ranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Re-orders the top candidates more precisely |
| Question answering | `deepset/xlm-roberta-base-squad2` (pretrained) | Can say "no answer" when the document does not contain it |

## 4. Workflow / Architecture

```
Citizen message (ar / en)
        │
        ▼
1. Preprocessing  (bayan-preproc-v1)
   PII masking → Unicode NFC → remove tatweel → normalise spaces
        │
        ├──► 2. Topic + sentiment classification
        ├──► 3. Named-entity recognition (PERSON / LOCATION / SERVICE)
        ├──► 4. Similar-case search (FAISS → Cross-Encoder re-rank)
        └──► 5. Question answering over service documents (separate demo)
        │
        ▼
Structured case (JSON response)
```

The same versioned preprocessing function is used in training and in serving, so the models always see text in the same form.

| Lab | Component |
|---|---|
| Lab 1 | Bilingual preprocessing and PII masking |
| Lab 2 | Transformer anatomy |
| Lab 3A | Topic classification: TF-IDF + SVM vs BERT |
| Lab 3B | NER and question answering |
| Lab 4 | Arabic dialect classification |
| Lab 5 | Semantic search |
| Final notebook | All components integrated into `analyze()` |

## 5. Results & Evaluation

Models are evaluated with **Accuracy, Precision, Recall and F1-score** (macro averages, so every class counts equally).

### Preprocessing (Lab 1)

| Check | Result |
|---|---|
| PII masking (60 test cases) | **60 / 60 masked (100% recall)** |

Tokenizer fertility (tokens per word, lower is better):

| Model | Arabic | English |
|---|---|---|
| XLM-R | 1.60 | 1.15 |
| mBERT | 2.23 | 1.15 |
| CAMeLBERT | **1.29** | 2.45 |

### Topic and sentiment classification (final test set)

| Task | Model | Accuracy | Macro F1 |
|---|---|---|---|
| Topic | TF-IDF + SVM | _TODO_ | _TODO_ |
| Topic | BERT | _TODO_ | _TODO_ |
| Sentiment | TF-IDF + SVM | _TODO_ | _TODO_ |
| Sentiment | BERT | _TODO_ | _TODO_ |

### Gulf dialect slice

| Model | Gulf Macro F1 | Test examples |
|---|---|---|
| BERT | _TODO_ | _TODO_ |
| Dialect-aware BERT | _TODO_ | _TODO_ |

### Demonstrations
- **NER:** _TODO — which entities were found in the example sentence._
- **Search:** _TODO — did re-ranking improve the order of the results?_
- **QA:** _TODO — did the model answer the answerable question and return no answer for the unanswerable one?_

### Error analysis
_TODO — summarise the main types of classification errors (without publishing citizen messages) and the fixes you suggest._

## 6. Technologies Used

- **Language:** Python 3
- **Environment:** Google Colab (GPU)
- **Data:** pandas, NumPy
- **Classical ML:** scikit-learn (TF-IDF, LinearSVC, metrics)
- **Transformers:** Hugging Face `transformers`, `datasets`, `accelerate`, PyTorch
- **Arabic NLP:** `arabert` preprocessor, CAMeLBERT, MARBERT
- **Search:** `sentence-transformers`, FAISS
- **Visualisation:** Matplotlib
- **Version control:** Git & GitHub

## 7. How to Run the Notebook

1. Upload the Bayan `Data/` folder to Google Drive.
2. Open `Bayan_Final_Project.ipynb` in Google Colab.
3. Select a GPU: **Runtime → Change runtime type → GPU**.
4. If your folder is in a different place, edit `DATA_DIR` in the data-loading cell.
5. Run **Runtime → Run all** (training takes about 15 minutes on a T4 GPU).
6. Call `analyze("your message")` to get the structured JSON response for any Arabic or English message.

## 8. Limitations & Future Improvements

**Limitations**
- The data is synthetic; dialect samples were generated from MSA and need review by native speakers.
- NER and QA use pretrained models and were not fine-tuned on Bayan data.
- The PII patterns cover common Saudi formats but do not guarantee complete coverage.

**Future improvements**
- Collect real (anonymised) feedback to replace the synthetic data, and have native speakers review the dialect samples.
- Add an **"other / unclear"** class or a confidence threshold, so messages that match no topic are not forced into a wrong category.
- Train on more dialect data (Gulf, Egyptian, Levantine, Maghrebi).
- Monitor the model in production and retrain when the message mix changes.
- Add an Arabic-language interface for staff who review the cases.

## 9. SDAIA Academy GitHub Repository Link

_TODO — paste the repository link here._
