# Bayan — Bilingual Citizen-Feedback NLP Service

**SDAIA Academy | SDA-AIE-211 — Natural Language Processing with Transformers | Final Project**

**Team:** _shoug, lujain, jowan_

---

## 1. Project Overview

Bayan is an NLP service that reads citizen feedback messages written in **Arabic (MSA and dialects) and English** and turns each message into a **structured case**. For every message, the service:

1. Masks personal data (phone numbers, national IDs, e-mails).
2. Cleans and normalises the text.
3. Classifies the **topic** (8 service categories) and the **sentiment**.
4. Extracts **named entities**: people, locations and organisations.
5. Retrieves **similar past messages** using semantic search and re-ranking.
6. Answers questions from a service document (**extractive QA**, separate demo).

**Extension:** Dialect-aware fine-tuning — a second topic classifier trained with extra Gulf-dialect examples, compared with the original model on Gulf messages.

## 2. Problem Description

Government services receive thousands of free-text messages a day, in two languages and several dialects, full of noise (emojis, elongation, typos) and personal data. Reading and routing them by hand is slow and inconsistent.

- **Problem:** unstructured Arabic/English messages must become structured, routable cases.
- **Purpose:** automatic classification, sentiment detection, entity extraction and similar-case retrieval.
- **Expected output:** for each message, one JSON response with the masked text, topic, sentiment, extracted entities and the most similar previous messages.

**Example**

Real output of `analyze()` for an English test message (similar cases shortened to two):

Input:
```
I submitted a service request in Jeddah, but I have not received any updates about its status.
```
Output:
```json
{
  "masked_text": "I submitted a service request in Jeddah, but I have not received any updates about its status.",
  "topic": "appointments",
  "sentiment": "neutral",
  "entities": [{"type": "LOC", "start": 32, "end": 39}],
  "similar_cases": [
    {"doc_id": "B008729", "score": 0.214},
    {"doc_id": "B003213", "score": -0.708}
  ]
}
```

## 3. Dataset & Model Used

### Dataset
All data is **synthetic teaching data** provided by SDAIA Academy; no real citizen records are used.

The project uses **`bayan_feedback.csv`**: 12,000 citizen messages (6,000 Arabic / 6,000 English) with `topic` (8 classes) and `sentiment` (negative / neutral / positive) labels, and a `dialect_region` column (English, Gulf, MSA, Levantine, Egyptian).

After masking, normalisation and removing duplicate texts, **11,496 messages** remain.

| Topic | Messages |
|---|---|
| appointments | 1,844 |
| billing | 1,721 |
| permits | 1,393 |
| waste | 1,369 |
| outage | 1,337 |
| account_access | 1,294 |
| digital_services | 1,281 |
| transport | 1,257 |

Sentiment: negative 5,016 · neutral 3,480 · positive 3,000.

The data is split into **70% training (8,046), 15% validation (1,725) and 15% test (1,725)**, stratified by topic, with a fixed random seed (42). The validation set is used for model choices; the test set is used only once, for the final comparison.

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
        ├──► 3. Named-entity recognition (PER / LOC / ORG)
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
| Topic | TF-IDF + SVM | 0.805 | 0.804 |
| Topic | **BERT** | **0.889** | **0.894** |
| Sentiment | TF-IDF + SVM | 0.883 | 0.881 |
| Sentiment | **BERT** | **0.906** | **0.904** |

Test set: 1,725 messages that were not used for training or model selection. BERT beats the TF-IDF baseline on both tasks: **+9.0 Macro-F1 points on topic** and **+2.3 points on sentiment**.

### Gulf dialect slice

| Model | Gulf Macro F1 | Test examples |
|---|---|---|
| BERT | **0.865** | 406 |
| Dialect-aware BERT | 0.863 | 406 |

Adding a second copy of the 2,005 Gulf training examples did **not** improve Gulf performance (0.863 vs 0.865, a negligible difference). The original model already handles Gulf messages well; duplicating the same examples adds no new information.

### Demonstrations
- **PII masking:** a fictional message with an Arabic-digit phone number, national ID and e-mail was fully masked to `[PHONE]`, `[ID]` and `[EMAIL]`.
- **NER:** in a mixed Arabic/English sentence, the model found all five entities correctly: الرياض and Jeddah (location), أحمد محمد and Sarah (person), SDAIA (organisation).
- **Search and re-ranking:** for an Arabic query about a delayed building permit, the first-stage search returned two unrelated "waiting for an appointment" messages in the top 5. After Cross-Encoder re-ranking, all 5 results were about permits. **Re-ranking clearly improved relevance**, including across languages (Arabic query, English results).
- **QA:** the model answered the answerable question correctly ("five" working days). For the unanswerable question about the fee amount, it did **not** abstain and returned "pay the required service fee", which does not give an amount. This shows the pretrained model can still produce a confident but wrong answer.
- **Integration:** `analyze()` returned a complete JSON response for one Arabic and one English message. Both test messages were about services outside the 8 Bayan topics (e.g. passport renewal), so the topic model was forced to pick the closest topic (transport / appointments).

### Error analysis
Four of the first five topic errors were predicted as **appointments**, the largest class in the data (1,844 messages). Many Bayan messages are vague ("still waiting for a reply") or mention two topics, and the model leans toward the most frequent class when the topic word is missing.

Suggested fixes:
1. Use class weights or balanced sampling so the model does not favour the largest class.
2. Add an "other / unclear" class or a confidence threshold, so vague or out-of-scope messages are flagged for a human instead of forced into a topic.
3. Train longer or try a stronger multilingual model (e.g. `xlm-roberta-base`) and compare on the validation set.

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
4. The notebook searches your Google Drive for `bayan_feedback.csv` automatically, so it can be in any folder.
5. Run **Runtime → Run all** (training takes about 15 minutes on a T4 GPU).
6. Call `analyze("your message")` to get the structured JSON response for any Arabic or English message.

## 8. Limitations & Future Improvements

**Limitations**
- The data is synthetic; dialect samples were generated from MSA and need review by native speakers.
- The split is random; the same citizen can appear in both training and test data, which may make scores slightly optimistic. A citizen-grouped split would be stricter.
- The classifier has no "other" class, so messages outside the 8 topics are always forced into one of them.
- The QA model did not abstain on the unanswerable test question.
- NER and QA use pretrained models and were not fine-tuned on Bayan data.
- The PII patterns cover common Saudi formats but do not guarantee complete coverage.

**Future improvements**
- Collect real (anonymised) feedback to replace the synthetic data, and have native speakers review the dialect samples.
- Add an **"other / unclear"** class or a confidence threshold, so messages that match no topic are not forced into a wrong category.
- Train on more dialect data (Gulf, Egyptian, Levantine, Maghrebi).
- Monitor the model in production and retrain when the message mix changes.
- Add an Arabic-language interface for staff who review the cases.

## 9. SDAIA Academy GitHub Repository Link
- **SDAIA Academy:** https://github.com/SDAIAAcademy
- **This project:** https://github.com/shoug9904/bayan-nlp-project
