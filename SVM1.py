
import pandas as pd
import streamlit as st
import pickle
import joblib

from sqlalchemy import create_engine, URL, text
from sqlalchemy.exc import SQLAlchemyError


# --------------------------------
# 1. LOAD MACHINE LEARNING MODELS
# --------------------------------

@st.cache_resource
def load_models():

    with open("svc_rcv.pkl", "rb") as f:
        model = pickle.load(f)

    imputer = joblib.load("impute")
    winsorizer = joblib.load("winzor")
    scaler = joblib.load("scale")

    return model, imputer, winsorizer, scaler


# --------------------------------
# 2. DATABASE CONNECTION
# --------------------------------

@st.cache_resource
def get_engine():

    db_config = st.secrets["mysql"]

    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=db_config["user"],
        password=db_config["password"],
        host=db_config["host"],
        port=int(db_config.get("port", 3306)),
        database=db_config["database"]
    )

    engine = create_engine(
        connection_url,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={"connect_timeout": 10}
    )

    return engine


# --------------------------------
# 3. PREDICTION FUNCTION
# --------------------------------

def predict_Y(data):

    model, impute, winzor, minmax = load_models()

    # Check empty dataset
    if data.empty:
        raise ValueError("Uploaded dataset is empty.")

    # Ensure numerical input
    data = data.apply(pd.to_numeric, errors="raise")

    # Preprocessing
    clean = pd.DataFrame(
        impute.transform(data),
        columns=data.columns,
        index=data.index
    )

    clean1 = pd.DataFrame(
        winzor.transform(clean),
        columns=data.columns,
        index=data.index
    )

    clean2 = pd.DataFrame(
        minmax.transform(clean1),
        columns=data.columns,
        index=data.index
    )

    # Model prediction
    prediction = model.predict(clean2)

    prediction = pd.DataFrame(
        prediction,
        columns=["letter_pred"],
        index=data.index
    )

    # Combine predictions and original data
    final = pd.concat([prediction, data], axis=1)

    return final


# --------------------------------
# 4. SAVE RESULTS TO MYSQL
# --------------------------------

def save_to_database(final):

    engine = get_engine()

    with engine.begin() as connection:

        connection.execute(text("SELECT 1"))

        final.to_sql(
            name="svm_test",
            con=connection,
            if_exists="append",
            index=False,
            chunksize=1000
        )


# --------------------------------
# 5. STREAMLIT APPLICATION
# --------------------------------

def main():

    st.set_page_config(
        page_title="Letter Classification",
        page_icon="📊",
        layout="wide"
    )

    st.title("Letter Classification")
    st.markdown(
        "### Support Vector Machine - Letter Prediction"
    )

    st.sidebar.header("Upload Dataset")

    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is None:

        st.info("Please upload a CSV or Excel file.")
        return

    try:

        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)

        else:
            data = pd.read_excel(uploaded_file)

        st.subheader("Uploaded Dataset")
        st.dataframe(data.head())

        st.write("Dataset shape:", data.shape)

    except Exception as e:

        st.error(f"File reading error: {e}")
        return

    if st.button("Predict", type="primary"):

        try:

            with st.spinner("Generating predictions..."):

                # Generate predictions
                result = predict_Y(data)

                st.success("Prediction completed successfully!")

                st.subheader("Prediction Results")
                st.dataframe(result)

                # Save to MySQL
                try:

                    save_to_database(result)

                    st.success(
                        "Predictions successfully saved to MySQL!"
                    )

                except SQLAlchemyError as db_error:

                    st.error(
                        "Prediction completed, but database saving failed."
                    )

                    st.exception(db_error)

                # Download predictions
                csv_data = result.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Predictions CSV",
                    data=csv_data,
                    file_name="svm_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)


if __name__ == "__main__":
    main()
