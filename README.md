

### 1. Setup
```bash
cd heart_disease_project

# Install dependencies (if not already installed)
pip install scikit-learn pandas numpy matplotlib seaborn jupyter

# Optional: XGBoost (drop-in for Gradient Boosting)
pip install xgboost

# Optional: Streamlit app
pip install streamlit
```



### 3. Train All 7 Models
```bash
python3 train_models.py
```
Output: model metrics table + saved artifacts in `models/`


### 5. Run Streamlit App
```bash
streamlit run app.py
```
