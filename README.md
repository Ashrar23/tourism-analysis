# 🧳 Tourism Experience Analytics

A Streamlit app for exploring tourism data and trying simple machine learning on it.

## What's inside
- **Explore:** tables, summary statistics and a correlation heatmap
- **Regression:** predict an attraction rating with a random forest
- **Classification:** predict the visit mode with a random forest
- **Recommendations:** suggest attractions from similar users and similar attraction types

Each view depends on the matching columns being present in the loaded data.

## Run it
```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn openpyxl
streamlit run src/app.py
```
Run from the project folder so the app finds `data/`.

**Built with:** Python · pandas · scikit-learn · Streamlit
