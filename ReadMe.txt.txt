Customer Churn Prediction – E-Commerce

Overview
Predicts whether e-commerce customers will churn, helping the company retain at-risk users.

Dataset
- Source: Kaggle
- Shape: 50,000 × 25
- Key Features: age, membership_years, login_frequency, session_duration_avg, total_purchases, average_order_value, cart_abandonment_rate, email_open_rate, churned (target), gender, country

Preprocessing
- Handled missing values and outliers
- One-hot encoded categorical variables (gender, country)
- Scaled numerical features using StandardScaler
- Applied SMOTE to handle class imbalance

Models and Performance
- Decision Tree / XGBoost trained on SMOTE-balanced data
- ROC-AUC: ~0.91
- Churn Class (1) Metrics:
  - Precision: 0.82
  - Recall: 0.84
  - F1-score: 0.83
- Model effectively identifies most at-risk customers with high recall

Installation
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn xgboost

Usage
1. Clone repo
2. Preprocess data
3. Train or load saved model (model.pkl)
4. Predict churn: model.predict(X_test)

Insights
Insights 1:
- Customer base is nearly balanced by gender: ~21,000 Male, ~21,000 Female, few Others.
- Most customers are from Western countries (USA, UK, Germany, etc.), fewer from Eastern countries (India, Japan).

- Insights 2:
- Customers who log in more frequently are less likely to churn (median: 12 for non-churned vs 8 for churned). 
- Actionable: Increase engagement with features like personalized content, notifications, rewards, or easier navigation to reduce churn.

- Insights 3:
- Churned customers contact customer service more often (median 7 vs 5 calls), suggesting unresolved issues contribute to churn.
- Actionable: Improve customer service response and resolution to reduce churn.

Insights 4:
- Churn rates are similar for Male and Female (~28%), so gender has little influence on churn.
- The ‘Other’ category shows slightly higher churn (~30.5%), but sample size is small, so the difference may not be significant.



Future Improvements
- Explore hyperparameter tuning with GridSearch or RandomizedSearch
- Try ensemble methods (Random Forest, XGBoost) for better stability
- Deploy with Streamlit or Flask for real-time predictions

Author
Piyush Nerkar 
Git Hub Repo
https://github.com/piyushnerkar/Customer_Churn_Prediction.git
