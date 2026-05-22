# 30 Viva Questions & Answers for Friendship Analysis Project

1. **What is the main objective of your project?**
   *Answer:* To build a machine learning model that predicts the strength of a friendship based on behavioral inputs and to present it via an interactive dashboard.

2. **Why did you use synthetic data instead of real data?**
   *Answer:* Strict privacy laws (like GDPR) make it incredibly difficult to obtain highly personal 1-on-1 communication metrics from thousands of individuals.

3. **What are the key features used in your dataset?**
   *Answer:* Messages per day, response time, calls per week, meetups per month, emotional support score, trust score, years of friendship, and social media interaction.

4. **What is the target variable in your model?**
   *Answer:* `Friendship_Category`, which has four classes: Close Friend, Good Friend, Casual Friend, and Distant Friend.

5. **How did you handle missing values?**
   *Answer:* We used Scikit-Learn's `SimpleImputer` with a 'median' strategy to handle any missing numerical data robustly without being skewed by outliers.

6. **Why use a LabelEncoder?**
   *Answer:* To convert the categorical target labels (like "Close Friend") into numerical formats (0, 1, 2, 3) that machine learning algorithms can process.

7. **What is Feature Scaling, and why did you use StandardScaler?**
   *Answer:* Feature scaling normalizes the range of independent variables. `StandardScaler` scales data so it has a mean of 0 and a variance of 1, which helps models like Logistic Regression and Neural Networks converge faster and perform better.

8. **Did you scale features before or after splitting the data? Why?**
   *Answer:* After splitting. We fit the scaler on the training data *only*, and then transform both train and test data to prevent data leakage.

9. **Which machine learning algorithms did you implement?**
   *Answer:* Logistic Regression, Random Forest Classifier, and an MLP Neural Network.

10. **Which model performed the best and why?**
    *Answer:* Random Forest performed the best (highest F1 score). It handles non-linear data well and is less prone to overfitting than a single decision tree or an MLP on relatively small tabular datasets.

11. **What is a Random Forest?**
    *Answer:* It is an ensemble learning method that constructs a multitude of decision trees during training and outputs the mode of the classes for classification tasks.

12. **How does an MLP Neural Network work in this context?**
    *Answer:* It's a feedforward artificial neural network consisting of an input layer, hidden layers, and an output layer. It learns complex, non-linear mappings between behavioral features and friendship categories.

13. **What is the difference between Accuracy and F1 Score?**
    *Answer:* Accuracy is the ratio of correct predictions to total predictions. F1 Score is the harmonic mean of Precision and Recall, which is particularly useful if class distributions are imbalanced.

14. **What is a Confusion Matrix?**
    *Answer:* A table used to describe the performance of a classification model. It shows True Positives, True Negatives, False Positives, and False Negatives.

15. **What does the ROC Curve represent?**
    *Answer:* The Receiver Operating Characteristic curve graphs the True Positive Rate against the False Positive Rate at various threshold settings.

16. **How do you calculate the Friendship Health Score in your app?**
    *Answer:* It's calculated dynamically in the Streamlit app using a weighted sum formula, where variables like Trust and Emotional Support carry the highest weight (35% each).

17. **What library did you use for the web dashboard?**
    *Answer:* Streamlit, a rapid web application framework for Python.

18. **How did you create the interactive graphs?**
    *Answer:* We used the `plotly` library to create dynamic, interactive charts like the Gauge Meter, Correlation Heatmap, and Feature Importance bar charts.

19. **What is the purpose of the `joblib` library in your pipeline?**
    *Answer:* It is used to serialize and save the trained model, scaler, and encoders so they can be quickly loaded by the Streamlit application without retraining.

20. **Explain how the AI Recommendation Engine works.**
    *Answer:* It uses rule-based logic to analyze specific inputs (like response time > 120 mins) alongside the predicted category to output actionable advice (e.g., "Plan a Meetup").

21. **What is a correlation heatmap?**
    *Answer:* A graphical representation of the correlation matrix representing the statistical relationships between all pairs of numeric variables in the dataset.

22. **What does Feature Importance tell us?**
    *Answer:* It indicates how much each input variable contributes to the model's final prediction.

23. **What was the most important feature according to your model?**
    *Answer:* Typically, 'Response Time' or 'Messages Per Day', as active communication strongly dictates relationship closeness.

24. **How do you prevent overfitting in a Random Forest?**
    *Answer:* By tuning hyperparameters like `max_depth` (which we limited to 10), and the inherent nature of bagging (training on random subsets of data and features).

25. **Why use an MLP with early stopping?**
    *Answer:* Early stopping halts training when the validation score stops improving, which prevents the neural network from overfitting to the training data.

26. **What is Streamlit's `@st.cache_resource` decorator used for?**
    *Answer:* It caches the loaded ML models in memory so that the app doesn't have to reload the heavy `.pkl` files every time the user clicks a button.

27. **What is the `stratify` parameter in `train_test_split`?**
    *Answer:* It ensures that the train and test sets have the same proportion of class labels as the original dataset.

28. **How could this application be used in the real world?**
    *Answer:* It could be integrated into social media platforms to help users manage their relationships or prompt them to reconnect with drifting friends.

29. **What is the biggest limitation of your project?**
    *Answer:* The reliance on manually inputted or synthetic data rather than live API streams, and the subjectivity of user-reported metrics like "Trust Score."

30. **How would you improve this system in the future?**
    *Answer:* I would integrate it with WhatsApp/Telegram APIs to automatically extract interaction frequencies and apply NLP for sentiment analysis on message content.
