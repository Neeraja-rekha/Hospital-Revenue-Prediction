import streamlit as st
import pandas as pd
import joblib
from datetime import date

st.set_page_config(
    page_title="Hospital Revenue Prediction",
    page_icon="🏥",
    layout="wide"
)

# Load the trained model and preprocessing files
@st.cache_resource
def load_artifacts():
    model = joblib.load("hospital_revenue_model (6).pkl")
    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    numerical_cols = joblib.load("numerical_cols.pkl")
    return model, scaler, list(feature_columns), list(numerical_cols)

try:
    model, scaler, feature_columns, numerical_cols = load_artifacts()
except Exception as e:
    st.error(
        "Could not load the model files. Keep app.py, "
        "hospital_revenue_model (6).pkl, scaler.pkl, "
        "feature_columns.pkl and numerical_cols.pkl in the same folder."
    )
    st.exception(e)
    st.stop()


st.title("🏥 Hospital Revenue Prediction")
st.write("Enter patient details, treatment expenses and estimate hospital revenue.")
st.divider()

# 1. PATIENT INFORMATION
st.header("1. Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Patient Age", min_value=0, max_value=120, value=30)

with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])

with col3:
    residence_area = st.selectbox(
        "Residence Area", ["Urban", "Rural", "Suburban"]
    )

col1, col2, col3 = st.columns(3)

with col1:
    department = st.selectbox(
        "Department",
        ["Pediatrics", "Emergency", "Orthopedics",
         "General Medicine", "Cardiology", "Oncology", "Obstetrics"]
    )

with col2:
    visit_type = st.selectbox(
        "Visit Type", ["OPD", "Inpatient", "Emergency", "Day Care"]
    )

with col3:
    diagnosis_severity = st.selectbox(
        "Diagnosis Severity", ["Mild", "Moderate", "Severe", "Critical"]
    )

# Doctor ID and visit date
doctor_prefix = {
    "Cardiology": "CARDR",
    "Emergency": "EMEDR",
    "General Medicine": "GENDR",
    "Obstetrics": "OBSDR",
    "Oncology": "ONCDR",
    "Orthopedics": "ORTDR",
    "Pediatrics": "PEDDR"
}

prefix = doctor_prefix[department]

doctor_options = [prefix + "01"]
doctor_options += sorted({
    col.replace("doctor_id_", "")
    for col in feature_columns
    if col.startswith("doctor_id_" + prefix)
})

doctor_options = list(dict.fromkeys(doctor_options))

col1, col2 = st.columns(2)

with col1:
    doctor_id = st.selectbox("Doctor ID", doctor_options)

with col2:
    visit_date = st.date_input("Visit Date", value=date.today())

st.divider()

# 2. TREATMENT INFORMATION
st.header("2. Treatment Information")

col1, col2, col3 = st.columns(3)

with col1:
    length_of_stay_days = st.number_input(
        "Length of Stay (Days)", min_value=0, value=1
    )

with col2:
    icu_days = st.number_input("ICU Days", min_value=0, value=0)

with col3:
    room_type = st.selectbox(
        "Room Type", ["General", "Private", "Semi-Private", "ICU"]
    )

col1, col2, col3 = st.columns(3)

with col1:
    surgery_performed = st.selectbox("Surgery Performed", ["No", "Yes"])

with col2:
    num_lab_tests = st.number_input(
        "Number of Lab Tests", min_value=0, value=1
    )

with col3:
    num_medications = st.number_input(
        "Number of Medications", min_value=0, value=1
    )

st.divider()

# 3. FINANCIAL INFORMATION
st.header("3. Financial Information")

col1, col2, col3 = st.columns(3)

with col1:
    consultation_charge = st.number_input(
        "Consultation Charge", min_value=0.0, value=500.0
    )

with col2:
    room_charge = st.number_input(
        "Room Charge", min_value=0.0, value=1000.0
    )

with col3:
    lab_charge = st.number_input(
        "Lab Charge", min_value=0.0, value=500.0
    )

col1, col2, col3 = st.columns(3)

with col1:
    pharmacy_charge = st.number_input(
        "Pharmacy Charge", min_value=0.0, value=500.0
    )

with col2:
    procedure_charge = st.number_input(
        "Procedure Charge", min_value=0.0, value=0.0
    )

with col3:
    discount_pct = st.number_input(
        "Discount Percentage",
        min_value=0.0,
        max_value=100.0,
        value=0.0
    )

col1, col2 = st.columns(2)

with col1:
    insurance_type = st.selectbox(
        "Insurance Type", ["Private", "Corporate", "Government"]
    )

with col2:
    payment_mode = st.selectbox(
        "Payment Mode", ["Insurance Claim", "Card", "Cash", "UPI"]
    )

insurance_covered_amount = st.number_input(
    "Insurance Covered Amount", min_value=0.0, value=0.0
)

st.divider()

# 4. PREDICTION
st.header("4. Submit Revenue")

if st.button("Submit Revenue", type="primary", use_container_width=True):

    if icu_days > length_of_stay_days:
        st.error("ICU Days cannot be greater than Length of Stay.")

    else:

        total_bill = (
            consultation_charge
            + room_charge
            + lab_charge
            + pharmacy_charge
            + procedure_charge
        )

        # Numerical values used by the saved model
        input_values = {
            "age": age,
            "length_of_stay_days": length_of_stay_days,
            "icu_days": icu_days,
            "num_lab_tests": num_lab_tests,
            "num_medications": num_medications,
            "consultation_charge": consultation_charge,
            "room_charge": room_charge,
            "lab_charge": lab_charge,
            "pharmacy_charge": pharmacy_charge,
            "procedure_charge": procedure_charge,
            "discount_pct": discount_pct,
            "visit_month": visit_date.month,
            "visit_day": visit_date.day,
            "visit_year": visit_date.year,
            "calculated_bill": total_bill
        }

        # Categorical values
        categorical_values = {
            "gender": gender,
            "residence_area": residence_area,
            "department": department,
            "doctor_id": doctor_id,
            "visit_type": visit_type,
            "diagnosis_severity": diagnosis_severity,
            "room_type": room_type,
            "surgery_performed": surgery_performed,
            "insurance_type": insurance_type,
            "payment_mode": payment_mode
        }

        # Create input row with expected model columns
        input_row = {column: 0 for column in feature_columns}

        for column, value in input_values.items():
            if column in input_row:
                input_row[column] = value

        for column, value in categorical_values.items():
            dummy_column = f"{column}_{value}"
            if dummy_column in input_row:
                input_row[dummy_column] = 1

        # Arrange features in training order
        input_df = pd.DataFrame([input_row], columns=feature_columns)

        # Scale numerical columns
        input_df[numerical_cols] = scaler.transform(
            input_df[numerical_cols]
        )

        try:
            prediction = float(model.predict(input_df)[0])

            st.success("Revenue prediction completed successfully!")

            st.subheader("Revenue Summary")

            st.metric(
            label="Estimated Hospital Revenue",
            value=f"₹{prediction:,.2f}"
            )

            st.caption(
                "This is an estimated revenue value generated by the "
                "trained Linear Regression model. It may differ from "
                "the actual revenue collected by the hospital."
            )

        except Exception as e:
            st.error(
                "Prediction could not be completed. "
                "Please check the model inputs."
            )
            st.exception(e)