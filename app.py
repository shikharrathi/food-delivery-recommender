import streamlit as st
from food_delivery_recommender import (
    generate_sample_data, preprocess, build_features, recommend
)

st.set_page_config(page_title="Food Delivery Recommender", page_icon="🍔")


@st.cache_data
def load_data():
    df = preprocess(generate_sample_data())
    features, _ = build_features(df)
    return df, features


st.title("🍔 Food Delivery Recommender")
st.write("Jo restaurants pasand hain select karo, baaki suggestions milenge.")

df, features = load_data()

liked = st.multiselect(
    "Pasand wale restaurants",
    options=df["restaurant"].tolist(),
    default=["Restaurant 003", "Restaurant 017"],
)

col1, col2, col3 = st.columns(3)
top_n = col1.slider("Kitne suggestions", 3, 10, 5)
max_time = col2.slider("Max delivery time (min)", 20, 55, 45)
max_price = col3.select_slider(
    "Max price for two",
    options=[150, 250, 400, 600, 900, 1200],
    value=1200,
)

if not liked:
    st.info("Kam se kam ek restaurant select karo.")
else:
    result = recommend(
        df, features, liked,
        top_n=top_n, max_time=max_time, max_price=max_price,
    )
    st.subheader("Recommendations")
    if result.empty:
        st.warning("Filters ke hisaab se koi restaurant nahi mila. Filters thode badhao.")
    else:
        st.dataframe(result)
