import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

st.set_page_config(page_title="AI Image Caption Generator")

st.title("AI Image Caption Generator")
st.write("Upload an image and the AI will describe it.")

@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    return processor, model

processor, model = load_model()

uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Generating Caption..."):

        inputs = processor(images=image, return_tensors="pt")

        output = model.generate(**inputs)

        caption = processor.decode(output[0], skip_special_tokens=True)

    st.subheader("Generated Caption")
    st.success(caption)