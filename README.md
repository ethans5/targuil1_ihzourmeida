
## Analysis of UK Parliament Debates (UK Hansard)

---

## 👥 Student Information

**ID1:** 345682546
**Name1:** Ethan Sarfati

**ID2:** 346915424
**Name2:** Ruben Bensimon

**Group:** 157125.01.5786.41

---

# 1. Introduction

This project, completed as part of the **Information Retrieval** course, focuses on the automatic processing and analysis of a large real-world textual corpus: the official debates of the UK Parliament (**UK Hansard**).
The objectives of the project are to:

* download the XML debate files,
* clean and preprocess the text, producing both tokenized and lemmatized versions,
* generate multiple document vector representations:
  **TF-IDF, BM25/Okapi, Word2Vec/GloVe, SimCSE, SBERT**,
* compute feature importance scores using **Information Gain** and **Chi-square**,
* export a complete Excel file containing all scores,
* compress each generated matrix individually as required.

The work implements a full modern NLP pipeline, from raw XML cleaning to semantic vector generation.

---

# 2. Dataset Description

The data is sourced from:
[https://www.theyworkforyou.com/pwdata/scrapedxml/debates/](https://www.theyworkforyou.com/pwdata/scrapedxml/debates/)

We downloaded **all XML files starting from `debates2023-06-28d.xml` up to the end of 2023**, totaling approximately **935 documents**.

Each file corresponds to a segment of a parliamentary debate held in the House of Commons.
Only the **textual content** is used; all XML markup is removed.

---

# 3. Complete Pipeline

## 3.1 Downloading (00_download.py)

The script:

* automatically generates all required URLs,
* downloads all XML files,
* handles network/connection errors,
* preserves the **exact original filenames**, which is essential for date-based grouping.

**Why this approach?**
Automation ensures reproducibility and avoids human mistakes across hundreds of files.

---

## 3.2 Cleaning & Tokenization (01_clean_and_lemmatize.py)

We produced two corpora:

### ✔ “Word” Corpus

* XML tags removed using BeautifulSoup,
* punctuation separated cleanly using custom regex rules,
* correct handling of internal apostrophes:

  * “don’t” remains one token
  * but `'hello'` becomes `'` + `hello`

### ✔ “Lemm” Corpus

* text processed with **spaCy** to extract lemmas,
* numbers, dates, and special characters removed.

**Why both versions?**

* “Word” → preserves original surface forms
* “Lemm” → reduces vocabulary size, improves semantic consistency

---

## 3.3 TF-IDF & BM25 (02_vectorize_tfidf.py)

We generated:

* **TFIDF-Word**
* **TFIDF-Lemm**
* **BM25-Word**
* **BM25-Lemm**

Parameters:

* `min_df = 5` → remove very rare words
* `max_df = 0.95` → remove overly frequent words
* English stop-words removed

All matrices were saved as **sparse .npz**.

During this stage, we also compared the vocabulary size of the Word vs Lemma versions.
The BM25 vocabularies were:

BM25-Word: 29,154 unique terms

BM25-Lemm: 22,133 unique lemmas

This represents a reduction of approximately 24% thanks to lemmatization.

Such a reduction significantly decreases matrix dimensionality, reduces sparsity, and leads to more stable feature importance scores.



**Why this choice?**

* TF-IDF is the standard IR baseline
* BM25 performs very well on short debate segments
* Sparse matrices are necessary due to extremely high dimensionality
* Lemmatization reduces the vocabulary by ~24%, improving efficiency and lowering memory usage

---

## 3.4 Word2Vec / GloVe (03_vectorize_w2v_glove.py)

Process:

* remove punctuation, digits, dates, and stop-words
* obtain word embeddings (Word2Vec trained on our corpus or GloVe pretrained vectors)
* compute document embeddings via **mean pooling**

Generated matrices:

* **W2V-Word**
* **W2V-Lemm**

**Why?**
Embeddings capture semantic relationships better than TF-IDF frequencies.

---

## 3.5 SimCSE (04_embed_simcse_sbert.py)

Model used:
**princeton-nlp/unsup-simcse-bert-base-uncased**

Characteristics:

* unsupervised contrastive learning
* excellent semantic similarity performance
* applied to **raw XML files**, as required by the assignment

Matrix produced:

* **SimCSE-Origin**

---

## 3.6 Sentence-BERT (SBERT)

Model used:
**sentence-transformers/all-MiniLM-L6-v2**

Advantages:

* compact 384-dimension embeddings
* fast and highly effective for retrieval and clustering

Matrix produced:

* **SBERT-Origin**

---

## 3.7 Feature Importance (05_feature_importance.py)

We computed feature importance on the TF-IDF matrices using:

* **Information Gain (Mutual Information)**
* **Chi-square (χ²)**

These metrics identify which terms are most discriminative across document groups (derived from dates).

### 🔍 Interpretation of χ² (added as requested):

> **A very high χ² score for a term indicates that this term appears disproportionately in certain document groups.
> For example, if the word “taiwan” obtains a high χ² score for a particular class, this implies that the debates in that class likely focused on a political discussion or current event related to Taiwan.**

This means χ² is not just a statistic: it reveals **specific themes** associated with particular debates.

The generated Excel file includes:

* one sheet per method and matrix,
* a “summary” sheet containing metadata, parameters, and statistics.

---

## 3.8 Matrix Compression (06_zip_each_matrix.py)

Each `.npz` matrix was compressed individually into its own `.zip` file, as required.

---

# 4. Results: Top-20 Most Important Features

The following tables summarize the top-20 words/lemmas with the highest Information Gain and Chi-square scores for each TF-IDF matrix.

(Values exactly match the contents of the generated Excel file.)

---

### 📌 **4.1 TFIDF-WORD – Information Gain**

| Rank | Word     | IG Score       |
| ---- | -------- | -------------- |
| 1    | hon      | 4.107647295    |
| 2    | government | 3.886814427  |
| 3    | long     | 3.777969872    |
| 4    | people   | 3.707935386    |
| 5    | young    | 3.656486718    |
| 6    | work     | 3.561654980    |
| 7    | house    | 3.557010899    |
| 8    | right    | 3.548723739    |
| 9    | years    | 3.521667258    |
| 10   | david    | 3.497760287    |
| 11   | time     | 3.466080716    |
| 12   | green    | 3.444806854    |
| 13   | member   | 3.442825420    |
| 14   | friend   | 3.440999495    |
| 15   | support  | 3.435813782    |
| 16   | john     | 3.423588370    |
| 17   | law      | 3.390980018    |
| 18   | mark     | 3.377098273    |
| 19   | members  | 3.364861551    |
| 20   | west     | 3.350523479    |


---

### 📌 **4.2 TFIDF-WORD – Chi-square**

| Rank | Word         | χ² Score      |
| ---- | ------------ | -------------- |
| 1    | parkinson    | 352.9719819    |
| 2    | taiwan       | 300.8580707    |
| 3    | iaea         | 286.0264426    |
| 4    | biosciences  | 281.1879372    |
| 5    | cptpp        | 271.7533228    |
| 6    | subscribed   | 270.4829462    |
| 7    | cpa          | 269.3954002    |
| 8    | rhs          | 258.0117938    |
| 9    | scooters     | 250.9294324    |
| 10   | isds         | 247.3026619    |
| 11   | wisley       | 245.1540980    |
| 12   | kosovo       | 231.8345576    |
| 13   | pedicab      | 222.9700845    |
| 14   | arbitrators  | 220.5465053    |
| 15   | cadet        | 207.3616768    |
| 16   | wastewater   | 206.8366234    |
| 17   | oath         | 202.8574296    |
| 18   | hartlepool   | 201.0688097    |
| 19   | dementia     | 199.1540744    |
| 20   | ins          | 194.1708243    |

---

### 📌 **4.3 TFIDF-LEMM – Information Gain**

| Rank | Lemma   | IG Score        |
| ---- | ------- | ---------------- |
| 1    | hon     | 4.107647295      |
| 2    | year    | 3.920518364      |
| 3    | government | 3.892475874  |
| 4    | long    | 3.886179196      |
| 5    | make    | 3.833358671      |
| 6    | work    | 3.826120594      |
| 7    | people  | 3.713683282      |
| 8    | member  | 3.701080570      |
| 9    | young   | 3.688174186      |
| 10   | right   | 3.627996135      |
| 11   | time    | 3.613287157      |
| 12   | support | 3.575463544      |
| 13   | house   | 3.571528113      |
| 14   | friend  | 3.543396257      |
| 15   | say     | 3.501268431      |
| 16   | david   | 3.497760287      |
| 17   | know    | 3.480903903      |
| 18   | mark    | 3.479638505      |
| 19   | need    | 3.455795735      |
| 20   | green   | 3.452116594      |


---

### 📌 **4.4 TFIDF-LEMM – Chi-square**

| Rank | Lemma      | χ² Score      |
| ---- | ---------- | -------------- |
| 1    | parkinson  | 331.0752548    |
| 2    | pedicab    | 309.1157806    |
| 3    | bodies     | 302.0447045    |
| 4    | bioscience | 291.1496192    |
| 5    | iaea       | 288.4348650    |
| 6    | taiwan     | 284.5833969    |
| 7    | cptpp      | 262.8965728    |
| 8    | rhs        | 256.9815848    |
| 9    | cpa        | 249.3744300    |
| 10   | wisley     | 244.1032137    |
| 11   | isds       | 242.8069957    |
| 12   | subscribe  | 233.7059074    |
| 13   | wastewater | 232.7245311    |
| 14   | scooter    | 229.5953587    |
| 15   | cadet      | 218.1197606    |
| 16   | kosovo     | 217.9342339    |
| 17   | delegated  | 204.6955049    |
| 18   | hartlepool | 203.1004068    |
| 19   | oath       | 200.2509559    |
| 20   | dementia   | 193.9993192    |


---

# 5. Limitations & Issues Encountered

* **Very large matrices → required sparse representation**
  Due to the large vocabulary and number of documents, dense matrices would exceed memory limits. Sparse formats were essential.

* **Complex text cleaning (apostrophes, punctuation, dates, malformed XML)**
  The Hansard files contain many irregularities requiring custom regex rules and robust preprocessing.

* **Considerable time needed for research and understanding of the tools**
  A significant portion of the project was spent learning how to correctly use spaCy, scikit-learn, BM25, sparse matrices, transformer-based embeddings, and feature selection metrics.

---

# 6. Conclusion

This project allowed us to:

* work with a large real-world XML corpus,
* apply multiple vectorization techniques (TF-IDF, BM25, W2V/GloVe, SimCSE, SBERT),
* compare word-based vs lemma-based representations,
* identify the most discriminative terms using IG and χ²,
* build a modular, reproducible NLP pipeline.

Modern semantic models like **SimCSE** and **SBERT** provide rich document embeddings, while TF-IDF/BM25 remain strong baselines for classical IR tasks.

All assignment requirements were fulfilled.

---

# 7. Reproducibility Commands

```bash
python -m venv .venv
Windows: .venv\Scripts\activate


pip install -r requirements.txt
python -m spacy download en_core_web_sm

python src/00_download.py
python src/01_clean_and_lemmatize.py
python src/02_vectorize_tfidf.py
python src/03_vectorize_w2v_glove.py
python src/04_embed_simcse_sbert.py
python src/05_feature_importance.py
python src/06_zip_each_matrix.py
```

---

