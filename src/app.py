# app.py
import os
import glob
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# Load & Merge Data

@st.cache_data
def load_data(data_folder="data"):
    files = glob.glob(os.path.join(data_folder, "*.csv")) + glob.glob(os.path.join(data_folder, "*.xlsx"))
    dfs = []
    for file in files:
        try:
            if file.endswith(".csv"):
                dfs.append(pd.read_csv(file))
            else:
                dfs.append(pd.read_excel(file))
        except Exception as e:
            st.warning(f"Could not load {file}: {e}")
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True, sort=False)


# Data Cleaning & Preprocessing

def clean_preprocess(df):
    df = df.copy()
    # Standardize strings
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.title()
        df[col].replace(["Nan", "None", ""], np.nan, inplace=True)

    # ID columns → int
    id_cols = [c for c in df.columns if 'Id' in c or c in ['UserId','AttractionId','ContinentId','CountryId','CityId','RegionId']]
    for col in id_cols:
        df[col] = df[col].fillna(0).astype(int)

    # Fill numeric columns (excluding IDs)
    num_cols = df.select_dtypes(include=np.number).columns
    feature_cols = [c for c in num_cols if c not in id_cols]
    for col in feature_cols:
        df[col] = df[col].fillna(df[col].mean())

    # Fill categorical columns
    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    return df


# EDA

def run_eda(df):
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write("### First 5 rows", df.head())
    st.write("### Data Types", df.dtypes)
    st.write("### Missing Values", df.isnull().sum())
    st.write("### Summary Stats", df.describe())

    # Correlation
    st.write("### Correlation Heatmap")
    corr = df.select_dtypes(include=np.number).corr()
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    # VisitMode Distribution
    if "VisitMode" in df.columns:
        st.write("### Visit Mode Distribution")
        fig, ax = plt.subplots()
        sns.countplot(data=df, x="VisitMode", ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    # Popular attractions
    if "Attraction" in df.columns and "Rating" in df.columns:
        st.write("### Top 10 Attractions by Average Rating")
        top_attr = df.groupby("Attraction")["Rating"].mean().sort_values(ascending=False).head(10)
        st.bar_chart(top_attr)


# Regression

def run_regression(df):
    st.subheader("Regression Task: Predict Ratings")
    
    if "Rating" not in df.columns:
        st.error("No 'Rating' column found for regression.")
        return
    
    df = clean_preprocess(df)
    features = df.select_dtypes(include=np.number).drop(columns=["Rating"], errors="ignore")
    target = df["Rating"]

    if features.empty:
        st.error("No numeric features available for regression.")
        return

    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    st.write("**R² Score:**", r2_score(y_test, preds))
    st.write("**MSE:**", mean_squared_error(y_test, preds))

    st.write("### Feature Importances")
    feat_imp = pd.Series(model.feature_importances_, index=features.columns).sort_values(ascending=False)
    st.bar_chart(feat_imp)

    # User Input
    st.write("### Predict Rating for New Input")
    input_data = {}
    for col in features.columns:
        if 'Id' in col or col in ['UserId', 'AttractionId', 'ContinentId', 'CountryId', 'CityId', 'RegionId']:
            input_data[col] = st.number_input(f"{col}", value=int(features[col].median()), step=1)
        else:
            input_data[col] = st.number_input(f"{col}", value=float(features[col].mean()))
    if st.button("Predict Rating"):
        input_df = pd.DataFrame([input_data])
        pred_rating = model.predict(input_df)[0]
        st.success(f"Predicted Rating: {pred_rating:.2f}")


# Classification

def run_classification(df):
    st.subheader("Classification Task: Predict Visit Mode")
    
    if "VisitMode" not in df.columns:
        st.error("No 'VisitMode' column found for classification.")
        return
    
    df = clean_preprocess(df)
    le = LabelEncoder()
    df["VisitModeEncoded"] = le.fit_transform(df["VisitMode"])
    y = df["VisitModeEncoded"]

    X = df.select_dtypes(include=np.number).drop(columns=["VisitModeEncoded"], errors="ignore")
    if X.empty:
        st.error("No numeric features available for classification.")
        return

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    weights = dict(zip(np.unique(y_train), class_weights))
    
    model = RandomForestClassifier(class_weight=weights, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    st.text(
        "Classification Report:\n" +
        classification_report(y_test, preds, labels=np.unique(y_test), target_names=le.classes_)
    )
    st.write("### Confusion Matrix")
    st.write(confusion_matrix(y_test, preds, labels=np.unique(y_test)))

    # User Input
    # User Input for Visit Mode Prediction
    st.write("### Predict Visit Mode for New Input")
    input_data = {}
    for col in X.columns:
        if 'Id' in col or col in ['UserId', 'AttractionId', 'ContinentId', 'CountryId', 'CityId', 'RegionId']:
            input_data[col] = st.number_input(f"{col}", value=int(X[col].median()), step=1)
        else:
            input_data[col] = st.number_input(f"{col}", value=float(X[col].mean()))
    if st.button("Predict Visit Mode"):
        input_df = pd.DataFrame([input_data])
        pred_class = model.predict(input_df)[0]
        st.success(f"Predicted Visit Mode: {le.inverse_transform([pred_class])[0]}")



# Recommendation

def run_recommendation(df):
    st.subheader("Recommendation System: Suggest Attractions")
    
    required_cols = {"UserId","AttractionId","Rating","AttractionType"}
    if not required_cols.issubset(df.columns):
        st.error(f"Dataset must have {required_cols} for recommendations.")
        return

    df = clean_preprocess(df)
    user_item = df.pivot_table(index='UserId', columns='AttractionId', values='Rating').fillna(0)
    user_sim = cosine_similarity(user_item)
    user_sim_df = pd.DataFrame(user_sim, index=user_item.index, columns=user_item.index)

    selected_user = st.selectbox("Select User ID", df['UserId'].unique())
    similar_users = user_sim_df[selected_user].sort_values(ascending=False).index[1:6]

    rec_items = df[df['UserId'].isin(similar_users)].groupby('AttractionId')['Rating'].mean()
    rated_by_user = df[df['UserId']==selected_user]['AttractionId'].tolist()
    rec_items = rec_items[~rec_items.index.isin(rated_by_user)]
    top_rec = rec_items.sort_values(ascending=False).head(10)

    st.write("### Top Recommended Attractions (Collaborative Filtering)")
    if top_rec.empty:
        st.info("No recommendations available for this user.")
    else:
        st.table(top_rec.reset_index().rename(columns={"AttractionId":"Attraction","Rating":"Predicted Rating"}))

    st.write("### Content-Based Filtering (Similar Attraction Types)")
    user_rated = df[df['UserId']==selected_user]
    top_types = user_rated['AttractionType'].value_counts().index[:3]
    content_rec = df[df['AttractionType'].isin(top_types)]
    content_rec = content_rec[~content_rec['AttractionId'].isin(user_rated['AttractionId'])]
    content_rec = content_rec.groupby('AttractionId')['Rating'].mean().sort_values(ascending=False).head(10)
    st.table(content_rec.reset_index().rename(columns={"AttractionId":"Attraction","Rating":"Predicted Rating"}))


# Streamlit Navigation

def main():
    st.sidebar.title("Tourism Experience Analytics")
 
    df = load_data()
    if df.empty:
        st.error("No data loaded. Please add CSV/XLSX files in the `data/` folder.")
        return

    st.sidebar.markdown("""
    Welcome! This app allows you to:
    - Explore the dataset (EDA)
    - Predict attraction ratings (Regression)
    - Predict user visit mode (Classification)
    - Get personalized attraction recommendations
    """)
    choice = st.sidebar.radio("Select Task", ["EDA","Regression","Classification","Recommendation"])
    if choice == "EDA":
        run_eda(df)
    elif choice == "Regression":
        run_regression(df)
    elif choice == "Classification":
        run_classification(df)
    elif choice == "Recommendation":
        run_recommendation(df)

if __name__ == "__main__":
    main()
