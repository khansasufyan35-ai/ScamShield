# ScamShield AI
### Phishing Website and SMS Spam Detection with Data Analysis

## 1. Project Overview

ScamShield AI is a Python-based project that analyzes phishing websites and spam SMS messages. It uses Machine Learning to classify suspicious websites and SMS messages.

The project also includes data cleaning, data analysis, visualizations, and a Streamlit application.

## 2. Project Objectives

- Analyze phishing website data.
- Analyze spam and normal SMS messages.
- Identify patterns in phishing websites and spam messages.
- Build Machine Learning models for classification.
- Display predictions through a Streamlit web application.

## 3. Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit
- Machine Learning

## 4. Datasets

### Phishing Website Dataset

The website dataset contains 31 columns, including website features and the target column `Result`.

The dataset used for analysis contains 5,849 records after preprocessing.

Target labels:
- `1` = Legitimate website
- `-1` = Phishing website

### SMS Spam Dataset

The SMS Spam Collection dataset contains SMS messages labelled as spam or normal.

Original dataset:
- Total messages: 5,572
- Normal messages: 4,825
- Spam messages: 747

After removing duplicate messages, 5,169 records remained for analysis.

## 5. Data Cleaning

The project includes the following data cleaning steps:

- Checking missing values
- Checking duplicate records
- Removing duplicate rows
- Converting website feature columns to numeric values
- Cleaning SMS message text
- Creating message length features
- Saving cleaned datasets as CSV files

Cleaned datasets are saved in the `data` folder.

## 6. Data Analysis Questions

### SMS Spam Analysis

1. How many spam and normal messages are present?
2. What percentage of messages are spam and normal?
3. Are spam messages longer than normal messages on average?
4. Which words are common in spam messages?
5. How does spam percentage vary by message length?

### Phishing Website Analysis

1. How many phishing and legitimate website records are present?
2. What percentage of records are phishing or legitimate?
3. How does the encoded URL length feature differ between the two classes?
4. How is the SSL feature distributed across phishing and legitimate websites?
5. How is the IP address feature distributed across the two classes?

## 7. Main Findings

### SMS Analysis

- The cleaned SMS dataset contains 5,169 messages.
- Normal messages: 4,516.
- Spam messages: 653.
- Spam messages represent 12.63% of the cleaned dataset.
- Spam messages have an average length of 137.66 characters.
- Normal messages have an average length of 70.87 characters.
- Common spam words include "call", "you", "your", and "free".

### Website Analysis

- The website dataset contains 5,849 records and 31 columns.
- No missing values or duplicate rows were found in the analyzed dataset.
- Phishing records: 3,019.
- Legitimate records: 2,830.
- Phishing records represent 51.62% of the dataset.
- The SSL feature shows different distributions across phishing and legitimate records.

## 8. Visualizations

The project generates charts for both datasets.

SMS charts:
- Spam vs normal message counts
- Message class percentages
- Message length distribution
- Common spam words
- Spam percentage by message length

Website charts:
- Phishing vs legitimate counts
- Website class percentages
- URL length feature comparison
- SSL feature comparison
- IP address feature comparison

Charts are saved in the `charts` folder as PNG images.

## 9. How to Run the Project

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Run SMS analysis:

```bash
python analysis.py
```

Run website analysis:

```bash
python website_analysis.py
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## 10. Project Structure

ScamShield_Ai/
├── __pycache__/
├── charts/
│   ├── q1_chart.png
│   ├── q2_chart.png
│   ├── q3_chart.png
│   ├── q4_chart.png
│   ├── q5_chart.png
│   ├── website_q1_chart.png
│   ├── website_q2_chart.png
│   ├── website_q3_chart.png
│   ├── website_q4_chart.png
│   └── website_q5_chart.png
├── data/
│   ├── phishing+websites/
│   ├── processed/
│   │   ├── cleaned_phishing_dataset.csv
│   │   └── clean_phishing.csv
│   ├── sms_dataset.csv/
│   │   └── SMSSpamCollection
│   └── clean.csv
├── models/
│   ├── feature_names.pkl
│   ├── scamshield_model.pkl
│   └── sms_model.pkl
├── app.py
├── analysis.py
├── website_analysis.py
├── explore_dataset.py
├── explore_sms_dataset.py
├── predict.py
├── preprocess_dataset.py
├── requirements.txt
├── README.md
├── style.css
├── test_sms_model.py
├── train_model.py
└── train_sms_model.py

## 11. Limitations

- Machine Learning predictions are not guaranteed to be correct.
- Some legitimate websites or messages may be classified incorrectly.
- Dataset patterns may not represent every real-world scam.
- The website dataset contains encoded feature values.

## 12. Conclusion

ScamShield AI combines data analysis and Machine Learning to study phishing websites and spam SMS messages. The project explores dataset patterns, creates visualizations, and provides a user interface for making predictions.

The project aims to support awareness of online scams and help users identify potentially suspicious content.