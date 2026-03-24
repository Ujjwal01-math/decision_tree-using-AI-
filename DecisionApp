import streamlit as st
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)
import matplotlib.pyplot as plt
from sklearn import tree as sk_tree
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────
st.set_page_config(page_title="Decision Tree App", page_icon="🌳", layout="wide")

st.title("🌳 Decision Tree Predictor")
st.caption(" Upload CSV → Select target  → train Model → predict ")

# ── Helper functions ─────────────────────────
def encode_categoricals(df):
    df_enc = df.copy()
    encoders = {}
    for col in df_enc.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le
    return df_enc, encoders

def is_classification(series):
    if series.dtype == object:
        return True
    if series.nunique() <= 15 and series.dtype in ['int64', 'int32', 'int8']:
        return True
    return False

# ── Sidebar ──────────────────────────────────
st.sidebar.header("⚙️ Settings")

task_override = st.sidebar.radio("Task type", ["Auto-detect", "Classification", "Regression"])
max_depth = st.sidebar.slider("Max depth", 1, 20, 4)
min_samples_split = st.sidebar.slider("Min samples to split", 2, 50, 5)
min_samples_leaf = st.sidebar.slider("Min samples in leaf", 1, 30, 2)
test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20) / 100
random_state = st.sidebar.number_input("Random seed", value=42, step=1)

# ── Step 1: Data Upload ───────────────────────
st.header("📂 Step 1 — Data Upload")

use_demo = st.checkbox(" Use Demo dataset   (Iris)")

df = None

if use_demo:
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['target'] = iris.target_names[iris.target.values]
    st.success("✅ Iris dataset loaded!")
else:
    uploaded = st.file_uploader(" Upload CSV file ", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"✅ {df.shape[0]} rows × {df.shape[1]} columns loaded!")

if df is not None:
    with st.expander("📋 Data preview"):
        st.dataframe(df.head(10))
        st.write(f"**Rows:** {df.shape[0]} | **Columns:** {df.shape[1]} | **Missing values:** {df.isnull().sum().sum()}")

    st.divider()

    # ── Step 2: Column Selection ──────────────
    st.header("🎯 Step 2 — Choose Column")

    all_cols = df.columns.tolist()
    target_col = st.selectbox("Target column ", all_cols, index=len(all_cols)-1)

    feature_cols = [c for c in all_cols if c != target_col]
    selected_features = st.multiselect("Feature columns", feature_cols, default=feature_cols)

    if not selected_features:
        st.warning("⚠️ Kam se kam ek feature select karein.")
        st.stop()

    # Task detection
    auto_clf = is_classification(df[target_col].dropna())
    if task_override == "Auto-detect":
        do_clf = auto_clf
    elif task_override == "Classification":
        do_clf = True
    else:
        do_clf = False

    st.info(f"Task: **{'Classification' if do_clf else 'Regression'}**")

    st.divider()

    # ── Step 3: Train ─────────────────────────
    st.header("🚀 Step 3 — Train ")

    if st.button("🌳  Train Decision Tree ", type="primary"):

        df_work = df[selected_features + [target_col]].dropna().copy()
        df_enc, encoders = encode_categoricals(df_work)

        X = df_enc[selected_features].values
        y = df_enc[target_col].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state)
        )

        if do_clf:
            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=int(random_state)
            )
        else:
            model = DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=int(random_state)
            )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Save to session state
        st.session_state.update({
            'model': model, 'encoders': encoders,
            'selected_features': selected_features,
            'target_col': target_col, 'do_clf': do_clf,
            'X_test': X_test, 'y_test': y_test, 'y_pred': y_pred,
            'X_train': X_train, 'y_train': y_train,
            'df': df, 'trained': True
        })
        st.success("✅ Model trained successfully!")

    # ── Results ───────────────────────────────
    if st.session_state.get('trained'):
        model      = st.session_state['model']
        encoders   = st.session_state['encoders']
        sel_feats  = st.session_state['selected_features']
        tgt        = st.session_state['target_col']
        do_clf     = st.session_state['do_clf']
        X_test_s   = st.session_state['X_test']
        y_test_s   = st.session_state['y_test']
        y_pred_s   = st.session_state['y_pred']
        X_train_s  = st.session_state['X_train']
        y_train_s  = st.session_state['y_train']
        df_orig    = st.session_state['df']

        st.divider()
        st.header("📊 Model Performance")

        if do_clf:
            acc       = accuracy_score(y_test_s, y_pred_s)
            train_acc = accuracy_score(y_train_s, model.predict(X_train_s))

            c1, c2, c3 = st.columns(3)
            c1.metric("Test Accuracy",  f"{acc*100:.1f}%")
            c2.metric("Train Accuracy", f"{train_acc*100:.1f}%")
            c3.metric("Tree Depth",     model.get_depth())

            # Confusion matrix
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test_s, y_pred_s)
            st.dataframe(pd.DataFrame(cm), use_container_width=True)

        else:
            rmse = np.sqrt(mean_squared_error(y_test_s, y_pred_s))
            mae  = mean_absolute_error(y_test_s, y_pred_s)
            r2   = r2_score(y_test_s, y_pred_s)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("R² Score", f"{r2:.3f}")
            c2.metric("RMSE",     f"{rmse:.3f}")
            c3.metric("MAE",      f"{mae:.3f}")
            c4.metric("Tree Depth", model.get_depth())

        # Feature importance
        st.subheader("🔑 Feature Importance")
        imp_df = pd.DataFrame({
            'Feature': sel_feats,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        st.bar_chart(imp_df.set_index('Feature'))

        # Tree structure text
        with st.expander("🌿 Tree Structure (Text)"):
            st.code(export_text(model, feature_names=sel_feats), language='text')

        # Tree visual
        with st.expander("🎨 Tree Visual Plot"):
            fig, ax = plt.subplots(figsize=(18, 6))
            class_names = None
            if do_clf and tgt in encoders:
                class_names = [str(c) for c in encoders[tgt].classes_]
            sk_tree.plot_tree(model, feature_names=sel_feats,
                              class_names=class_names,
                              filled=True, rounded=True, fontsize=8, ax=ax)
            st.pyplot(fig)
            plt.close()

        st.divider()

        # ── Step 4: Predict ───────────────────
        st.header("🔮 Step 4 — Predict")

        cols = st.columns(min(3, len(sel_feats)))
        user_inputs = {}

        for i, feat in enumerate(sel_feats):
            with cols[i % 3]:
                orig = df_orig[feat] if feat in df_orig.columns else None
                if orig is not None and orig.dtype == object:
                    user_inputs[feat] = st.selectbox(feat, orig.dropna().unique().tolist())
                else:
                    user_inputs[feat] = st.number_input(
                        feat,
                        min_value=float(df_orig[feat].min()),
                        max_value=float(df_orig[feat].max()),
                        value=float(df_orig[feat].mean()),
                        format="%.4f"
                    )

        if st.button("🎯 Predict!", type="primary"):
            row = {}
            for feat in sel_feats:
                val = user_inputs[feat]
                if feat in encoders:
                    val = encoders[feat].transform([str(val)])[0]
                row[feat] = val

            arr  = np.array([[row[f] for f in sel_feats]])
            pred = model.predict(arr)[0]

            if tgt in encoders:
                pred = encoders[tgt].inverse_transform([int(pred)])[0]

            st.success(f"### 🎯 Prediction: **{pred}**")

            if do_clf:
                proba = model.predict_proba(arr)[0]
                classes = model.classes_
                if tgt in encoders:
                    labels = [str(encoders[tgt].inverse_transform([int(c)])[0]) for c in classes]
                else:
                    labels = [str(c) for c in classes]

                prob_df = pd.DataFrame({'Class': labels, 'Probability (%)': np.round(proba*100, 2)})
                prob_df = prob_df.sort_values('Probability (%)', ascending=False)
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

else:
    st.info("👆 Upar CSV upload karein ya Demo checkbox tick karein.")
