import streamlit as st

st.set_page_config(page_title="Machine Learning Project", layout="wide")

pages = [
    st.Page("views/home.py", title="Home", default=True),
    st.Page("views/numerical.py", title="Numerical Data (Insurance)"),
    st.Page("views/images.py", title="Images (Flowers)"),
    st.Page("views/text.py", title="Text (SMS Spam)"),
]

st.navigation(pages).run()