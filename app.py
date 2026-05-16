import streamlit as st
import numpy as np
import tensorflow as tf
import joblib

# -----------------------------------
# Page Config
# -----------------------------------

st.set_page_config(
    page_title="Calorie Predictor",
    page_icon="🔥",
    layout="centered"
)

# -----------------------------------
# Custom CSS
# -----------------------------------

st.markdown("""
<style>

/* App Background */
.stApp{
    background: linear-gradient(
        135deg,
        #141e30,
        #243b55
    );
}

/* Glass Container */

.block-container{
    background: rgba(255,255,255,0.05);

    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);

    border-radius:20px;

    border:1px solid rgba(
        255,
        255,
        255,
        0.1
    );

    padding:2rem 3rem !important;

    margin-top:3rem !important;
    margin-bottom:3rem !important;

    box-shadow:
    0px 8px 32px rgba(
        0,
        0,
        0,
        0.37
    );
}


/* Text */

h1,h2,h3,p,label{
    color:white !important;
}


/* Input styling */

div[data-baseweb="input"],
div[data-baseweb="input"]>div,
div[data-baseweb="select"]>div{

    background-color:
    rgba(255,255,255,0.1)
    !important;

    border-radius:10px
    !important;

    border:1px solid rgba(
        255,
        255,
        255,
        0.2
    ) !important;
}


/* Number Input Fix */

.stNumberInput > div > div{

    background-color:
    rgba(255,255,255,0.1)
    !important;

    border-radius:10px
    !important;

    border:1px solid rgba(
        255,
        255,
        255,
        0.2
    ) !important;
}


/* Input text */

.stNumberInput input,
div[data-baseweb="input"] input,
div[data-baseweb="select"] div{

    color:white !important;
    background:transparent !important;
}


/* +/- buttons */

button[kind="stepUp"],
button[kind="stepDown"]{

    background:transparent !important;
    color:white !important;
    border:none !important;
}


/* Button */

.stButton > button{

    background:
    linear-gradient(
        45deg,
        #ff416c,
        #ff4b2b
    ) !important;

    color:white !important;

    border:none !important;

    border-radius:10px !important;

    width:100% !important;

    padding:0.8rem !important;

    font-size:18px !important;

    font-weight:bold !important;

    box-shadow:
    0 4px 15px rgba(
        255,
        75,
        43,
        0.4
    );
}


.stButton > button:hover{

    transform:
    translateY(-3px);

    box-shadow:
    0 8px 25px rgba(
        255,
        75,
        43,
        0.6
    );
}


/* Spinner */

.stSpinner{
    color:white !important;
}


/* Hide Streamlit UI */

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
visibility:hidden;
}

</style>

""", unsafe_allow_html=True)


# -----------------------------------
# Load Model
# -----------------------------------

@st.cache_resource
def load_models():

    model = tf.keras.models.load_model(
        "calorie_model.keras"
    )

    scaler = joblib.load(
        "scaler.pkl"
    )

    return model, scaler


model, scaler = load_models()


# -----------------------------------
# Header
# -----------------------------------

st.markdown(
"""
<h1 style='text-align:center;'>
🔥 Calorie Burn Predictor
</h1>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<p style='text-align:center;'>
Enter your exercise details below to predict calories burned.
</p>
""",
unsafe_allow_html=True
)

st.write("")


# -----------------------------------
# Inputs
# -----------------------------------

col1,col2,col3,col4=st.columns(4)

with col1:
    gender=st.selectbox(
        "Gender",
        ["Male","Female"]
    )

with col2:
    age=st.number_input(
        "Age",
        min_value=1,
        value=25
    )

with col3:
    height=st.number_input(
        "Height (cm)",
        min_value=50,
        value=170
    )

with col4:
    weight=st.number_input(
        "Weight (kg)",
        min_value=10,
        value=70
    )



col5,col6,col7=st.columns(3)

with col5:
    duration=st.number_input(
        "Duration (min)",
        min_value=1,
        value=30
    )

with col6:
    heart_rate=st.number_input(
        "Heart Rate",
        min_value=40,
        value=120
    )

with col7:
    body_temp=st.number_input(
        "Body Temp (°C)",
        min_value=35.0,
        value=37.0,
        format="%.1f"
    )


st.write("")
st.write("")


# -----------------------------------
# Predict
# -----------------------------------

_,middle,_=st.columns([1,2,1])

with middle:

    if st.button("Predict Calories"):

        with st.spinner(
            "Calculating calories..."
        ):

            gender_value=(
                1 if gender=="Male"
                else 0
            )

            input_data=np.array([[
                gender_value,
                age,
                height,
                weight,
                duration,
                heart_rate,
                body_temp
            ]])

            input_scaled=scaler.transform(
                input_data
            )

            prediction=model.predict(
                input_scaled,
                verbose=0
            )

            calories=prediction[0][0]

        st.markdown(
            f"""
            <div style="
                text-align:center;
                padding:20px;
                border-radius:12px;
                background:rgba(
                    76,
                    175,
                    80,
                    0.2
                );
                border:1px solid rgba(
                    76,
                    175,
                    80,
                    0.5
                );
                margin-top:20px;
            ">

            <div style="
                color:#81c784;
                font-size:24px;
                font-weight:bold;
            ">

            ✅ Estimated Calories Burned:
            {calories:.2f} kcal

            </div>

            </div>
            """,
            unsafe_allow_html=True
        )