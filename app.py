import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

# --- Page Configuration ---
st.set_page_config(
    page_title="Friendship Analytics Dashboard",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .metric-card {
        background-color: #2D2D2D;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #4A90E2;
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #4A90E2;
    }
    .metric-label {
        font-size: 1rem;
        color: #B0B0B0;
    }
    .close-friend { color: #28a745; font-weight: bold; }
    .good-friend { color: #17a2b8; font-weight: bold; }
    .casual-friend { color: #ffc107; font-weight: bold; }
    .distant-friend { color: #dc3545; font-weight: bold; }
    .ai-rec {
        background-color: #1a1a2e;
        padding: 15px;
        border-left: 5px solid #4A90E2;
        border-radius: 5px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Models & Data ---
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('models/best_model.pkl')
        scaler = joblib.load('models/pipeline_scaler.pkl')
        encoder = joblib.load('models/pipeline_encoder.pkl')
        imputer = joblib.load('models/pipeline_imputer.pkl')
        return model, scaler, encoder, imputer
    except Exception as e:
        return None, None, None, None

@st.cache_data
def load_data():
    data_path = 'dataset/friendship_data_5000.csv'
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

@st.cache_data
def load_metrics():
    metrics_path = 'models/model_metrics.json'
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None

model, scaler, encoder, imputer = load_artifacts()
df_full = load_data()
model_metrics = load_metrics()

if model is None:
    st.error("Model artifacts not found. Please run the training pipeline first.")
    st.stop()

# --- Sidebar Controls ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3128/3128303.png", width=100)
st.sidebar.title("Behavioral Inputs")
st.sidebar.markdown("Adjust the metrics to predict friendship strength.")

messages_per_day = st.sidebar.number_input("Messages Per Day", min_value=0, max_value=500, value=20)
response_time = st.sidebar.number_input("Response Time (Minutes)", min_value=1, max_value=10080, value=60)
calls_per_week = st.sidebar.number_input("Calls Per Week", min_value=0, max_value=100, value=2)
meetups_per_month = st.sidebar.number_input("Meetups Per Month", min_value=0, max_value=100, value=2)
emotional_support = st.sidebar.slider("Emotional Support Score", min_value=1, max_value=10, value=5)
trust_score = st.sidebar.slider("Trust Score", min_value=1, max_value=10, value=5)
years_of_friendship = st.sidebar.number_input("Years of Friendship", min_value=0.1, max_value=100.0, value=3.0, step=0.5)
social_media = st.sidebar.slider("Social Media Interaction", min_value=0, max_value=10, value=5)

predict_btn = st.sidebar.button("🔮 Analyze Friendship", use_container_width=True)

# --- Logic: Health Score & Recommendations ---
def calculate_health_score():
    # Base weight calculation out of 100
    trust_weight = (trust_score / 10) * 35
    emotion_weight = (emotional_support / 10) * 35
    meetup_weight = min(meetups_per_month / 4, 1.0) * 15
    comm_weight = min(messages_per_day / 50, 1.0) * 10
    time_weight = min(years_of_friendship / 10, 1.0) * 5
    score = trust_weight + emotion_weight + meetup_weight + comm_weight + time_weight
    return min(max(score, 0), 100)

def generate_ai_recommendations(pred_label, health_score):
    recs = []
    if trust_score < 6:
        recs.append("🔍 **Build Trust:** Try to be more vulnerable and reliable in your commitments to build foundational trust.")
    if emotional_support < 6:
        recs.append("🫂 **Be Supportive:** Offer more active listening and emotional availability when they go through tough times.")
    if meetups_per_month < 1 and response_time > 120:
        recs.append("📅 **Plan a Meetup:** Your digital communication is sparse; bridging the gap with an in-person hangout can heavily boost connection.")
    if messages_per_day < 5 and calls_per_week == 0:
        recs.append("📱 **Reach Out:** Initiate a quick call or text just to check in without needing a specific reason.")
    
    if len(recs) == 0:
        recs.append("🌟 **Maintain the Bond:** You have a very healthy dynamic! Keep communicating openly and making time for each other.")
        
    return recs

# --- Main Interface ---
st.title("🤝 AI Friendship Behavior Analysis System")
st.markdown("A complete Machine Learning framework to analyze relationship dynamics based on behavioral patterns.")

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Prediction Hub", "📈 Model Comparison", "🔍 Analytics & Heatmaps", "📈 ROC & Matrices"])

# ----------------- TAB 1: Prediction Hub -----------------
with tab1:
    if predict_btn:
        input_data = pd.DataFrame([[
            messages_per_day, response_time, calls_per_week, meetups_per_month,
            emotional_support, trust_score, years_of_friendship, social_media
        ]], columns=[
            'Messages_Per_Day', 'Response_Time_Minutes', 'Calls_Per_Week', 'Meetups_Per_Month',
            'Emotional_Support_Score', 'Trust_Score', 'Years_of_Friendship', 'Social_Media_Interaction'
        ])
        
        input_imputed = imputer.transform(input_data)
        input_scaled = scaler.transform(input_imputed)
        
        pred_encoded = model.predict(input_scaled)[0]
        pred_label = encoder.inverse_transform([pred_encoded])[0]
        probabilities = model.predict_proba(input_scaled)[0]
        confidence = probabilities[pred_encoded] * 100
        health_score = calculate_health_score()
        
        css_map = {
            "Close Friend": "close-friend",
            "Good Friend": "good-friend",
            "Casual Friend": "casual-friend",
            "Distant Friend": "distant-friend"
        }
        pred_class = css_map.get(pred_label, "")
        
        colA, colB, colC = st.columns([1, 1, 1.5])
        with colA:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Category</div>
                <div class="metric-value {pred_class}">{pred_label}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with colB:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">AI Confidence</div>
                <div class="metric-value">{confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        with colC:
            # Plotly Gauge for Health Score
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = health_score,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Friendship Health Score"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 40], 'color': "lightcoral"},
                        {'range': [40, 60], 'color': "lemonchiffon"},
                        {'range': [60, 80], 'color': "lightgreen"},
                        {'range': [80, 100], 'color': "forestgreen"}
                    ],
                }
            ))
            fig_gauge.update_layout(height=200, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        st.markdown("### 🤖 AI Recommendation Engine")
        recommendations = generate_ai_recommendations(pred_label, health_score)
        for rec in recommendations:
            st.markdown(f'<div class="ai-rec">{rec}</div>', unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        report = f"Friendship Report\nCategory: {pred_label}\nHealth Score: {health_score:.1f}/100\nConfidence: {confidence:.2f}%\n"
        st.download_button("📥 Download Prediction Report", data=report, file_name="friendship_report.txt", mime="text/plain")

    else:
        st.info("👈 Adjust inputs in the sidebar and click **Analyze Friendship**.")


# ----------------- TAB 2: Model Comparison -----------------
with tab2:
    st.header("📈 Model Comparison Dashboard")
    if model_metrics:
        # Create DataFrame for bar chart
        eval_data = []
        for m_name, m_stats in model_metrics.items():
            eval_data.append({"Model": m_name, "Metric": "Accuracy", "Score": m_stats["Accuracy"]})
            eval_data.append({"Model": m_name, "Metric": "Precision", "Score": m_stats["Precision"]})
            eval_data.append({"Model": m_name, "Metric": "Recall", "Score": m_stats["Recall"]})
            eval_data.append({"Model": m_name, "Metric": "F1 Score", "Score": m_stats["F1_Score"]})
            
        eval_df = pd.DataFrame(eval_data)
        fig_comp = px.bar(eval_df, x="Model", y="Score", color="Metric", barmode="group",
                          title="Performance Metrics Across Evaluated Models", color_discrete_sequence=px.colors.qualitative.Set2)
        fig_comp.update_layout(yaxis=dict(range=[0.8, 1.0]))
        st.plotly_chart(fig_comp, use_container_width=True)
    else:
        st.warning("Model metrics not found. Run the pipeline.")

# ----------------- TAB 3: Analytics & Heatmaps -----------------
with tab3:
    st.header("🔍 Dataset Analytics Dashboard")
    if df_full is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Class Distribution")
            class_counts = df_full['Friendship_Category'].value_counts().reset_index()
            class_counts.columns = ['Category', 'Count']
            fig_pie = px.pie(class_counts, values='Count', names='Category', hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col2:
            st.subheader("Feature Importance")
            if hasattr(model, 'feature_importances_'):
                features = df_full.drop('Friendship_Category', axis=1).columns
                imp_df = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_}).sort_values(by='Importance')
                fig_imp = px.bar(imp_df, x='Importance', y='Feature', orientation='h')
                st.plotly_chart(fig_imp, use_container_width=True)
            
        st.subheader("Correlation Heatmap")
        numeric_df = df_full.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
        st.plotly_chart(fig_corr, use_container_width=True)

# ----------------- TAB 4: ROC & Matrices -----------------
with tab4:
    st.header("📈 ROC Curve & Confusion Matrix")
    if model_metrics and "Random Forest" in model_metrics:
        best_model_stats = model_metrics["Random Forest"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Confusion Matrix (Best Model)")
            cm = best_model_stats.get("Confusion_Matrix")
            if cm:
                classes = encoder.classes_ if encoder else ["C0", "C1", "C2", "C3"]
                fig_cm = px.imshow(cm, text_auto=True, x=classes, y=classes,
                                   labels=dict(x="Predicted Label", y="True Label"), color_continuous_scale='Blues')
                st.plotly_chart(fig_cm, use_container_width=True)
                
        with col2:
            st.subheader("ROC Curve (Approximate)")
            roc_data = best_model_stats.get("ROC")
            if roc_data:
                fig_roc = go.Figure()
                fig_roc.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
                
                classes = encoder.classes_ if encoder else ["0", "1", "2", "3"]
                for i, class_name in enumerate(classes):
                    class_id = str(i)
                    if class_id in roc_data:
                        fpr = roc_data[class_id]["fpr"]
                        tpr = roc_data[class_id]["tpr"]
                        auc = roc_data[class_id]["auc"]
                        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{class_name} (AUC={auc:.2f})", mode='lines'))
                        
                fig_roc.update_layout(xaxis_title='False Positive Rate', yaxis_title='True Positive Rate')
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.info("ROC Data not available.")
