"""
Heart Disease Risk Factor Analysis — Streamlit App
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Heart Disease Risk Analyzer" , page_icon="❤️", layout="wide")                                  

# ── Load data & results ─────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('data/heart.csv')
    with open('models/results.json') as f:
        results = json.load(f)
    with open('models/feature_importances.json') as f:              
        fi = json.load(f)
    return df, results, fi

@st.cache_resource
def load_models(df):
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                          random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "Decision Tree":       (DecisionTreeClassifier(max_depth=5, random_state=42), False),
        "Random Forest":       (RandomForestClassifier(n_estimators=100, random_state=42), False),
        "SVM":                 (SVC(probability=True, kernel='rbf', random_state=42), True),
        "KNN":                 (KNeighborsClassifier(n_neighbors=5), True),
        "Naïve Bayes":         (GaussianNB(), False),
        "Gradient Boosting":   (gb, False),
    }
    trained = {}
    for name, (model, ns) in models.items():
        Xtr = X_train_sc if ns else X_train.values
        Xte = X_test_sc  if ns else X_test.values
        model.fit(Xtr, y_train)
        trained[name] = (model, ns, Xte, y_test)
    return trained, scaler, X_test, y_test

df, results, fi = load_data()
trained_models, scaler, X_test, y_test = load_models(df)

# ── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/heart-with-pulse.png", width=80)
st.sidebar.title("❤️ Heart Disease\nRisk Analyzer")
page = st.sidebar.radio("Navigate", [
    "📊 Dashboard", "🔍 Predict Risk", "📈 Model Comparison",
    "🔬 Feature Analysis", "📋 Data Explorer"
])
st.sidebar.markdown("---")
st.sidebar.caption("7 ML Models | UCI Heart Dataset")

# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("❤️ Heart Disease Risk Factor Analysis")
    st.markdown("**Multi-Model Classification Study using Patient Data**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Patients", len(df))
    c2.metric("Positive Cases", int(df['target'].sum()))
    c3.metric("Risk Rate", f"{df['target'].mean()*100:.1f}%")
    best = max(results, key=lambda k: results[k]['roc_auc'])
    c4.metric("Best AUC", f"{results[best]['roc_auc']:.3f}", best)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Target Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        vals = [int((df['target']==0).sum()), int((df['target']==1).sum())]
        ax.pie(vals, labels=['No Disease', 'Disease'], colors=['#3498db','#e74c3c'],
               autopct='%1.1f%%', startangle=90, wedgeprops={'edgecolor':'white','linewidth':2})
        st.pyplot(fig)

    with col2:
        st.subheader("Model Performance Overview")
        scores = {n: r['roc_auc'] for n, r in results.items()}
        fig, ax = plt.subplots(figsize=(5, 4))
        colors = ['#2ecc71' if v == max(scores.values()) else '#3498db' for v in scores.values()]
        ax.barh(list(scores.keys()), list(scores.values()), color=colors, edgecolor='white')
        ax.set_xlabel('ROC-AUC')
        ax.set_xlim(0.7, 1.0)
        ax.axvline(0.9, color='red', linestyle='--', alpha=0.4, linewidth=1)
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("Feature Distributions")
    feat = st.selectbox("Select Feature", [c for c in df.columns if c != 'target'])
    fig, ax = plt.subplots(figsize=(10, 4))
    for t, color, label in zip([0,1], ['#3498db','#e74c3c'], ['No Disease','Disease']):
        ax.hist(df[df['target']==t][feat], bins=25, alpha=0.6, color=color, label=label, edgecolor='white')
    ax.legend()
    ax.set_xlabel(feat)
    ax.set_title(f'{feat} Distribution by Target')
    st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Risk":
    st.title("🔍 Predict Heart Disease Risk")
    st.markdown("Enter patient data to get predictions from all 7 models.")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Age", 20, 80, 50)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x==0 else "Male")
        cp  = st.selectbox("Chest Pain Type", [0,1,2,3],
                           format_func=lambda x: f"Type {x} ({'Typical Angina' if x==0 else 'Atypical Angina' if x==1 else 'Non-Anginal Pain' if x==2 else 'Asymptomatic'})")
        trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 210, 120)
        chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200)
    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
        restecg = st.selectbox("Resting ECG Results", [0,1,2],
                               format_func=lambda x: f"{'Normal' if x==0 else 'ST-T Abnormality' if x==1 else 'LV Hypertrophy'}")
        thalach = st.slider("Max Heart Rate Achieved", 60, 210, 150)
        exang = st.selectbox("Exercise Induced Angina", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
    with col3:
        oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.5, 1.0, 0.1)
        slope = st.selectbox("Slope of Peak Exercise ST", [0,1,2],
                             format_func=lambda x: f"{'Upsloping' if x==0 else 'Flat' if x==1 else 'Downsloping'}")
        ca = st.selectbox("Major Vessels (0-3) Flourosopy", [0,1,2,3])
        thal = st.selectbox("Thal", [0,1,2],
                            format_func=lambda x: f"{'Normal' if x==0 else 'Fixed Defect' if x==1 else 'Reversable Defect'}")

    patient = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                         thalach, exang, oldpeak, slope, ca, thal]])
    patient_sc = scaler.transform(patient)

    if st.button("🔮 Predict with All 7 Models", use_container_width=True):
        st.markdown("---")
        st.subheader("Prediction Results")
        preds = []
        cols = st.columns(7)
        model_names = list(trained_models.keys())

        for i, name in enumerate(model_names):
            model, ns, _, _ = trained_models[name]
            inp = patient_sc if ns else patient
            pred = model.predict(inp)[0]
            prob = model.predict_proba(inp)[0][1]
            preds.append((name, pred, prob))
            with cols[i]:
                emoji = "🔴" if pred == 1 else "🟢"
                st.metric(name.replace(" ", "\n"), f"{emoji} {'Risk' if pred==1 else 'Safe'}",
                          f"{prob*100:.1f}% prob")

        st.markdown("---")
        risk_votes = sum(1 for _, p, _ in preds if p == 1)
        avg_prob = np.mean([pr for _, _, pr in preds])

        r1, r2, r3 = st.columns(3)
        r1.metric("Consensus", f"{risk_votes}/7 models predict RISK",
                  "High Risk" if risk_votes >= 4 else "Low Risk")
        r2.metric("Average Risk Probability", f"{avg_prob*100:.1f}%")
        r3.metric("Verdict", "⚠️ HIGH RISK" if risk_votes >= 4 else "✅ LOW RISK")

# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Comparison":
    st.title("📈 Model Performance Comparison")

    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    scores_df = pd.DataFrame({m: {n: results[n][m] for n in results} for m in metrics})
    st.dataframe(scores_df.style.highlight_max(color='lightgreen').format("{:.4f}"), use_container_width=True)

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📊 Bar Comparison", "📉 ROC Curves", "🔢 Confusion Matrices"])

    with tab1:
        metric = st.selectbox("Select Metric", metrics)
        fig, ax = plt.subplots(figsize=(10, 5))
        vals = [results[n][metric] for n in results]
        colors = ['#2ecc71' if v == max(vals) else '#3498db' for v in vals]
        ax.bar(list(results.keys()), vals, color=colors, edgecolor='white')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_"," ").title()} — All Models')
        plt.xticks(rotation=20, ha='right')
        plt.tight_layout()
        st.pyplot(fig)

    with tab2:
        fig, ax = plt.subplots(figsize=(10, 7))
        roc_colors = ['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6','#1abc9c','#e67e22']
        X_test_arr = X_test.values
        X_test_sc_arr = scaler.transform(X_test)
        for (name, (model, ns, Xte, yt)), color in zip(trained_models.items(), roc_colors):
            y_prob = model.predict_proba(Xte)[:,1]
            fpr, tpr, _ = roc_curve(yt, y_prob)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC={roc_auc:.3f})')
        ax.plot([0,1],[0,1],'k--', alpha=0.4)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves — All 7 Models')
        ax.legend(loc='lower right', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    with tab3:
        model_choice = st.selectbox("Select Model", list(results.keys()))
        cm = results[model_choice]['confusion_matrix']
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No Disease','Disease'],
                    yticklabels=['No Disease','Disease'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(f'Confusion Matrix — {model_choice}')
        st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Feature Analysis":
    st.title("🔬 Feature Importance Analysis")

    tab1, tab2 = st.tabs(["🌳 Tree-Based Importances", "📊 Correlation"])

    with tab1:
        model_choice = st.selectbox("Model", [n for n in fi.keys()])
        importances = fi[model_choice]
        sorted_fi = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
        fig, ax = plt.subplots(figsize=(9, 6))
        vals = list(sorted_fi.values())
        cmap = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(vals)))
        ax.barh(list(sorted_fi.keys())[::-1], vals[::-1], color=cmap[::-1], edgecolor='white')
        ax.set_xlabel('Importance Score')
        ax.set_title(f'{model_choice} — Feature Importances', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

    with tab2:
        fig, ax = plt.subplots(figsize=(12, 9))
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, square=True, linewidths=0.5, ax=ax, annot_kws={'size': 8})
        ax.set_title('Feature Correlation Matrix', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Data Explorer":
    st.title("📋 Dataset Explorer")
    st.metric("Shape", f"{df.shape[0]} rows × {df.shape[1]} columns")
    st.dataframe(df, use_container_width=True)
    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)
    st.download_button("📥 Download CSV", df.to_csv(index=False), "heart.csv", "text/csv")
