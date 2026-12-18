import pandas as pd
import streamlit as st
from sqlalchemy import create_engine
import joblib, pickle

model1 = pickle.load(open('svc_rcv.pkl', 'rb'))
impute = joblib.load('impute')
winzor = joblib.load('winzor')
minmax = joblib.load('scale')

def predict_Y(data, user, pw, host, port, db):
    engine = create_engine(f"mysql+pymysql://{user}:{pw}@{host}:{port}/{db}")

    clean = pd.DataFrame(impute.transform(data), columns=data.columns)
    clean1 = pd.DataFrame(winzor.transform(clean), columns=data.columns)
    clean2 = pd.DataFrame(minmax.transform(clean1), columns=data.columns)

    prediction = pd.DataFrame(model1.predict(clean2), columns=['letter_pred'])
    final = pd.concat([prediction, data], axis=1)

    final.to_sql('svm_test', con=engine, if_exists='replace', chunksize=1000, index=False)
    return final

def main():
    st.title("Letter Classification")
    st.sidebar.title("Letter Classification")

    html_temp = """
    <div style="background-color:tomato;padding:10px">
    <h2 style="color:white;text-align:center;">Letter prediction </h2>
    </div>
    """
    st.markdown(html_temp, unsafe_allow_html=True)
    st.text("")

    uploadedFile = st.sidebar.file_uploader("Upload a file", type=['csv', 'xlsx'], accept_multiple_files=False, key="fileUploader")
    data = None
    if uploadedFile is not None:
        try:
            data = pd.read_csv(uploadedFile)
        except:
            try:
                data = pd.read_excel(uploadedFile)
            except:
                data = pd.DataFrame()
    else:
        st.sidebar.warning("Upload a CSV or Excel file.")

    html_temp = """
    <div style="background-color:tomato;padding:10px">
    <p style="color:white;text-align:center;">Add DataBase Credientials </p>
    </div>
    """
    st.sidebar.markdown(html_temp, unsafe_allow_html=True)

    user = st.sidebar.text_input("user", "Type Here")
    pw = st.sidebar.text_input("password", type="password")
    host = st.sidebar.text_input("host", "Type Here")
    port = st.sidebar.text_input("port", "3306")
    db = st.sidebar.text_input("database", "Type Here")

    if st.button("Predict"):
        if data is None or data.empty:
            st.warning("Pehle CSV ya Excel file upload karo.")
        else:
            result = predict_Y(data, user, pw, host, port, db)
            import seaborn as sns
            cm = sns.light_palette("yellow", as_cmap=True)
            st.table(result.style.background_gradient(cmap=cm).format(precision=2))

if __name__ == '__main__':
    main()
