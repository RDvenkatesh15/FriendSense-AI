# System Architecture Diagram

This diagram outlines the complete architecture of the AI-Based Friendship Behavior Analysis System.

```mermaid
graph TD
    subgraph "Data Layer"
        A[Synthetic Data Generation] -->|Outputs 5000 records| B[(friendship_data_5000.csv)]
        B --> C[Data Preprocessing]
    end

    subgraph "Machine Learning Pipeline"
        C -->|Missing Value Imputation| D[SimpleImputer]
        D -->|Feature Scaling| E[StandardScaler]
        E -->|Label Encoding| F[LabelEncoder]
        
        F --> G{Model Training}
        G --> H[Logistic Regression]
        G --> I[Random Forest Classifier]
        G --> J[MLP Neural Network]
        
        I -->|Selected Best Model| K[best_model.pkl]
        H --> L[Model Evaluation Metrics]
        I --> L
        J --> L
        L --> M[model_metrics.json]
    end

    subgraph "Streamlit Web Dashboard"
        N[User Inputs] --> O[Input Preprocessing]
        K -.-> O
        O --> P[Prediction Engine]
        
        P --> Q[Prediction Hub UI]
        P --> R[Health Score Algorithm]
        P --> S[AI Recommendation Engine]
        
        M -.-> T[Model Comparison Dashboard]
        B -.-> U[Analytics & Heatmaps Dashboard]
    end
```
