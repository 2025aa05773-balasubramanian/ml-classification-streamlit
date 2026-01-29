# Classification Models Deployment using Streamlit

## a. Problem Statement
The objective of this project is to implement multiple machine learning classification models on a classification dataset, evaluate their performance using standard metrics, and deploy them through an interactive Streamlit web application.

## b. Dataset Description
Dataset Name: Breast Cancer Wisconsin Dataset  
Source: UCI Machine Learning Repository  
Number of Instances: 569  
Number of Features: 30  
Type: Binary Classification (Malignant = 1, Benign = 0)

The dataset satisfies the minimum requirements of the assignment:
- Minimum Features: 12 ✔
- Minimum Instances: 500 ✔

---

## c. Models Used and Evaluation Metrics

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|--------|---------|------|----------|--------|---------|------|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| KNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9561 | 0.9937 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| XGBoost (Ensemble) | 0.9561 | 0.9901 | 0.9467 | 0.9861 | 0.9660 | 0.9058 |

---

## Observations on Model Performance

| ML Model | Observation |
|--------|------------|
| Logistic Regression | Achieved the highest accuracy and MCC score, indicating strong performance and excellent class separation. |
| Decision Tree | Simple and interpretable but showed lower performance and signs of overfitting. |
| KNN | Performed well with high recall and F1 score, sensitive to scaling and choice of K. |
| Naive Bayes | Fast and efficient, but slightly less accurate due to independence assumptions. |
| Random Forest (Ensemble) | Robust and stable, performed better than single models by reducing overfitting. |
| XGBoost (Ensemble) | Showed excellent balance between precision and recall, demonstrating the strength of boosting techniques. |
