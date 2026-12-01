import streamlit as st

st.title("Machine Learning Project")
st.write("Choose the type of data you want to work with.")

col1, col2, col3 = st.columns(3, gap="large")

with col1:
    with st.container(border=True):
        st.subheader("Numerical Data")
        st.write("Predict the yearly medical insurance charges of a patient.")
        st.markdown(
            "- Input: age, sex, BMI, children, smoker, region\n"
            "- Models: Linear Regression, Voting Regressor (Linear Regression + KNN)"
        )
        st.page_link("views/numerical.py", label="Open Numerical Data")

with col2:
    with st.container(border=True):
        st.subheader("Images")
        st.write("Classify a flower photo as daisy, sunflower or tulip.")
        st.markdown(
            "- Input: an uploaded image\n"
            "- Models: Logistic Regression, KNN, K-Means"
        )
        st.page_link("views/images.py", label="Open Images")

with col3:
    with st.container(border=True):
        st.subheader("Text")
        st.write("Detect whether an SMS message is spam, in English or Arabic.")
        st.markdown(
            "- Input: the SMS text\n"
            "- Models: Logistic Regression, Linear SVM (TF-IDF features)"
        )
        st.page_link("views/text.py", label="Open Text")