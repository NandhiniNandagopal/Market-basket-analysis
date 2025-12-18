import streamlit as st
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules

st.set_page_config(page_title="Market Basket Analysis", layout="wide")

st.title("🛒 Market Basket Analysis (FP-Growth)")
st.write("Upload a groceries-style dataset and discover association rules.")

# File upload
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

# Parameters
st.sidebar.header("Parameters")
min_support = st.sidebar.slider("Minimum Support", 0.01, 0.1, 0.02, 0.01)
min_confidence = st.sidebar.slider("Minimum Confidence", 0.1, 1.0, 0.3, 0.05)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    required_cols = {"Member_number", "Date", "itemDescription"}
    if not required_cols.issubset(df.columns):
        st.error("CSV must contain: Member_number, Date, itemDescription")
    else:
        # Create transactions
        transactions = (
            df.groupby(["Member_number", "Date"])["itemDescription"]
            .apply(list)
            .tolist()
        )

        # One-hot encoding
        all_items = sorted(set(item for t in transactions for item in t))
        encoded_data = []

        for t in transactions:
            row = {item: 0 for item in all_items}
            for item in t:
                row[item] = 1
            encoded_data.append(row)

        basket = pd.DataFrame(encoded_data)

        # FP-Growth
        frequent_itemsets = fpgrowth(
            basket,
            min_support=min_support,
            use_colnames=True
        )

        st.subheader("Frequent Itemsets")
        st.dataframe(frequent_itemsets.sort_values("support", ascending=False))

        if not frequent_itemsets.empty:
            rules = association_rules(
                frequent_itemsets,
                metric="confidence",
                min_threshold=min_confidence
            )

            st.subheader("Association Rules")
            st.dataframe(
                rules[["antecedents", "consequents", "support", "confidence", "lift"]]
                .sort_values("confidence", ascending=False)
            )
        else:
            st.warning("No frequent itemsets found. Try lowering support.")
