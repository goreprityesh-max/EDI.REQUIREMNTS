import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Crop Health Analyser")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/crop_model_v2.keras")

model = load_model()
labels = open("models/labels_v2.txt").read().splitlines()
advice = json.load(open("app/advice.json"))

st.title("AI Crop Health Analyser")
st.write("Take or upload a photo of a **tomato or potato leaf**.")

file = st.camera_input("Take a photo")
if file is None:
    file = st.file_uploader("Or upload a photo", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB").resize((224, 224))
    st.image(img, width=300)
    probs = model.predict(np.expand_dims(np.array(img), 0), verbose=0)[0]
    i = int(np.argmax(probs))
    conf = float(probs[i])

    if labels[i] == "Not_a_leaf":
        st.warning("This does not look like a tomato or potato leaf. Please take a close photo of one leaf.")
    elif conf < 0.60:
        st.warning("Not sure. Please retake the photo in good light, close to one leaf.")
    else:
        name = labels[i].replace("___", " - ").replace("_", " ")
        st.success(name + " (" + str(round(conf * 100, 1)) + "% sure)")
        a = advice.get(labels[i], {})
        st.write("**About:** " + a.get("about", ""))
        st.write("**What to do:** " + a.get("do", ""))
        if a.get("see_expert"):
            st.write("**See an expert:** " + a["see_expert"])