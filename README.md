# ScamShield AI
### Phishing Website and SMS Spam Detection with Data Analysis

## 1. Project Overview

ScamShield AI is a Python project that detects phishing websites and spam SMS messages using AI models. It combines data analysis, model comparison, explainable results and a Streamlit web application.

## 2. Project Objectives

- Analyze phishing website data and SMS spam data.
- Find patterns in phishing URLs and spam messages.
- Train several AI models, compare them fairly, and keep the best one.
- Explain every result (which URL signs or which words caused it).
- Offer the detector through an easy web application.

## 3. Technologies Used

- Python, Pandas, NumPy, Matplotlib
- Scikit-learn (Random Forest, Gradient Boosting, Logistic Regression, Decision Tree, Naive Bayes, Linear SVM, TF-IDF)
- Streamlit (web app)
- Pytest (automatic tests)

## 4. Datasets

**Phishing Website Dataset:** 31 columns (30 features + `Result`). 5,849 records after removing duplicates: 3,019 phishing (51.62%) and 2,830 legitimate. Labels: `1` = Legitimate, `-1` = Phishing.

**SMS Spam Collection:** 5,572 messages originally (4,825 normal, 747 spam). After removing duplicates: 5,169 messages (4,516 normal, 653 spam = 12.63%).

## 5. Data Cleaning

- Checking missing values and duplicates, removing duplicates.
- Converting website feature columns to numbers.
- Cleaning SMS text and creating a message length feature.
- Saving cleaned files in `data/`.

## 6. Data Analysis Questions

**SMS:** (1) how many spam and normal messages, (2) what percentage is spam, (3) are spam messages longer, (4) which words are common in spam, (5) how the spam rate changes with length.

**Websites:** (1) how many phishing and legitimate records, (2) class percentages, (3) URL length feature by class, (4) SSL feature by class, (5) IP address feature by class.

Main findings: spam messages average 137.66 characters against 70.87 for normal messages, and common spam words are "call", "you", "your" and "free". The website dataset is balanced and the SSL feature differs strongly between the classes.

## 6A. Advanced Features

| Feature | What it does |
|---|---|
| Model comparison | Several algorithms are trained and compared with 5-fold cross-validation. The winner is chosen on training data only, never on the test set. |
| Hybrid website score | AI model probability + rule-based red flags (IP address, @ symbol, shortener, fake brand names, scam words, odd endings) + a trusted-domain list. |
| Explainable SMS results | Shows the spam probability and the exact words that pushed the model toward spam. |
| Bulk scanner | Upload a CSV or paste many links or messages, scan them together, download the results. |
| Persistent history | Every scan is saved in `data/scan_history.json` and survives refresh and restart. |
| Wrong-input check | A message typed in the Website Scanner, or a link typed in the SMS Scanner, is detected and the user is guided to the right page. |
| Automatic tests | `test_scamshield.py` has tests for URL detection, lookalike domains, website predictions and SMS predictions. |

## 7. AI Models and Results

### SMS model (selected: Linear SVM with calibrated probabilities)
Features: word (1-2 grams) and character (2-5 grams) TF-IDF.

| Model | CV spam F1 | Test accuracy |
|---|---|---|
| Naive Bayes (baseline) | 0.810 | 96.3% |
| Naive Bayes (word + char) | 0.952 | 98.9% |
| Logistic Regression | 0.965 | 98.9% |
| **Linear SVM (calibrated)** | **0.966** | **99.1%** |

Selected model on the unseen test set: accuracy 99.13%, spam precision 96.9%, spam recall 96.1%, F1 96.5%. The baseline caught only 70% of spam; the selected model catches 96%.

### Website model (selected: Random Forest)
Input: the 10 features that can be worked out from the URL text.

| Model | CV accuracy | Test accuracy |
|---|---|---|
| **Random Forest** | **89.6%** | **88.5%** |
| Gradient Boosting | 89.5% | 88.4% |
| Decision Tree | 89.5% | 87.8% |
| Logistic Regression | 88.5% | 87.3% |

Selected model: accuracy 88.55%, phishing precision 91.37%, recall 85.93%, F1 88.57%.

The website risk score is 70+ High, 40-69 Medium, below 40 Low. Exact numbers for your own run appear on **Insights > Model Report** after training.

## 8. How to Run the Project

```bash
python -m pip install -r requirements.txt

# prepare data (first time only)
python preprocess_dataset.py
python analysis.py
python website_analysis.py

# train and compare models (creates models/ and the model report)
python train_model.py
python train_sms_model.py

# web app
python -m streamlit run app.py
```

Run the automatic tests (optional):

```bash
python -m pip install pytest
python -m pytest -q
```

## 9. Project Structure

```
ScamShield_Ai/
├── .streamlit/config.toml
├── charts/
├── data/
│   ├── phishing+websites/
│   ├── processed/
│   ├── sms_dataset.csv/SMSSpamCollection
│   ├── clean.csv
│   └── scan_history.json
├── models/
│   ├── scamshield_model.pkl, feature_names.pkl, sms_model.pkl
│   └── metrics_website.json, metrics_sms.json
├── app.py              Streamlit web app
├── predict.py          website predictor, rules, SMS explanation
├── train_model.py      website model training and comparison
├── train_sms_model.py  SMS model training and comparison
├── test_scamshield.py  automatic tests
├── analysis.py, website_analysis.py, preprocess_dataset.py
├── explore_dataset.py, explore_sms_dataset.py, test_sms_model.py
├── requirements.txt
└── README.md
```

## 10. Limitations

- Predictions are not guaranteed to be correct.
- The website model reads only the URL text. It cannot see domain age, traffic or page content.
- The 20 other dataset features need live website data, so the model does not use them.
- The SMS model was trained on English messages. Urdu and Roman Urdu messages may be classified poorly.
- The SMS dataset is clean and well known, so accuracy on real, messy messages can be lower than the reported 99%.
- The trusted-domain list is short and does not cover every legitimate site.
- Some patterns in the website dataset (for example, hyphens in phishing domains) may not match real-world scams.

## 11. Conclusion

ScamShield AI combines data analysis, fairly compared AI models, rule-based security checks and explainable results. It keeps a permanent scan history, and reports honestly how well its models perform. The project aims to support awareness of online scams and help users spot suspicious content.
