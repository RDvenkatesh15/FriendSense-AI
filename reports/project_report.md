# Project Report: AI-Based Friendship Behavior Analysis System Using Machine Learning

## 1. Abstract
The "AI-Based Friendship Behavior Analysis System" is a novel application of Machine Learning that seeks to quantify and classify human relationships based on objective behavioral and communication metrics. By evaluating features such as interaction frequency, response time, trust, and emotional support, the system predicts the strength of a friendship across four distinct categories (Close, Good, Casual, Distant). Furthermore, the application features an interactive dashboard that offers a "Friendship Health Score" and actionable AI-driven recommendations.

## 2. Problem Statement
Human relationships are complex and highly subjective. People often struggle to objectively evaluate the health and trajectory of their friendships. There is a lack of data-driven tools available to the general public that analyze behavioral input to provide insights into relationship dynamics, flag potential issues (such as drifting apart), and suggest ways to improve bonds.

## 3. Objectives
- To synthesize a realistic dataset reflecting varied friendship dynamics.
- To train and compare multiple Machine Learning algorithms (Logistic Regression, Random Forest, MLP Neural Network) on behavioral data.
- To build a predictive model capable of categorizing friendship strength with high accuracy.
- To develop an interactive web dashboard for real-time analysis, complete with a Friendship Health Score, AI recommendations, and interactive model performance charts.

## 4. Literature Survey
While Sentiment Analysis and Social Network Analysis (SNA) are common in predicting user behavior on platforms like Facebook and Twitter, applying supervised learning to direct, 1-on-1 interpersonal behavioral metrics (like response times and trust scores) is a relatively unexplored niche in consumer-facing AI. This project draws inspiration from behavioral psychology metrics combined with modern classification algorithms.

## 5. Methodology
1. **Data Generation:** A robust, balanced dataset of 5,000 records was generated.
2. **Data Preprocessing:** Imputation (Median) for missing values, StandardScaler for feature normalization, and LabelEncoder for the categorical target.
3. **Model Training & Evaluation:** Three algorithms were evaluated using Train-Test splits. Accuracy, Precision, Recall, and F1 scores were computed.
4. **UI Integration:** The selected best model was deployed via a Streamlit web application.

## 6. Algorithms Used
- **Logistic Regression:** A baseline linear model for multiclass classification.
- **Random Forest Classifier (Selected Model):** An ensemble learning method utilizing multiple decision trees to improve predictive accuracy and control over-fitting. It achieved the highest F1 Score (~0.988).
- **Multi-Layer Perceptron (MLP) Neural Network:** A deep learning approach with hidden layers to capture non-linear relationships.

## 7. Results
The Random Forest Classifier outperformed the other models, achieving a 98.8% accuracy and F1 score. Feature Importance analysis revealed that *Response Time*, *Messages Per Day*, and *Trust Score* were the most heavily weighted factors in determining friendship strength.

## 8. Conclusion
The project successfully demonstrated that interpersonal relationship strength can be effectively modeled and predicted using behavioral data. The interactive Streamlit dashboard bridges the gap between complex ML models and end-users, providing an intuitive, presentation-ready platform for relationship analytics.

## 9. Future Scope
- Integration with real-world messaging APIs (e.g., WhatsApp, Telegram) to automatically pull communication metrics rather than relying on manual user input.
- Utilizing NLP (Natural Language Processing) to perform sentiment analysis on the text of the messages to add an emotional context feature.
