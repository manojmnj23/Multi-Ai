import streamlit as st
import torch
import faiss
import numpy as np
import pandas as pd
from PIL import Image
import open_clip
import whisper
import tempfile

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="Multimodal Retail Chatbot",
    layout="wide"
)

st.title("Multimodal Retail Chatbot")
st.write("Retail product discovery using text, image, and voice inputs")

# ---------------------------------
# Load Models
# ---------------------------------
@st.cache_resource
def load_models():
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai"
    )
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    whisper_model = whisper.load_model("base")
    return clip_model, preprocess, tokenizer, whisper_model

clip_model, preprocess, tokenizer, whisper_model = load_models()

# ---------------------------------
# Load Data & Embeddings
# ---------------------------------
df = pd.read_csv("data/data.csv")
image_embeddings = np.load("image_embeddings.npy")

index = faiss.IndexFlatIP(image_embeddings.shape[1])
index.add(image_embeddings)

# ---------------------------------
# Sidebar Inputs
# ---------------------------------
st.sidebar.header("Search Options")

text_query = st.sidebar.text_input(
    "Enter product search text",
    placeholder="e.g. black sports shoes"
)

uploaded_image = st.sidebar.file_uploader(
    "Upload a product image",
    type=["jpg", "png"]
)

voice_file = st.sidebar.file_uploader(
    "Upload a voice query (.wav)",
    type=["wav", "mp3"]
)

top_k = st.sidebar.slider(
    "Number of recommendations",
    min_value=3,
    max_value=10,
    value=5
)

# ---------------------------------
# Helper Functions
# ---------------------------------
def search_by_text(query, k):
    tokens = tokenizer([query])
    with torch.no_grad():
        emb = clip_model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    _, indices = index.search(emb.numpy(), k)
    return indices[0]

def search_by_image(image, k):
    img_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        emb = clip_model.encode_image(img_tensor)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    _, indices = index.search(emb.numpy(), k)
    return indices[0]

def transcribe_audio(audio_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_file.read())
        tmp_path = tmp.name
    result = whisper_model.transcribe(tmp_path)
    return result["text"]

# ---------------------------------
# Perform Search
# ---------------------------------
st.subheader("Recommended Products")

results = None
query_used = None

if voice_file is not None:
    st.info("Voice input detected. Transcribing...")
    query_used = transcribe_audio(voice_file)
    st.success(f"Transcribed text: **{query_used}**")
    results = search_by_text(query_used, top_k)

elif text_query:
    query_used = text_query
    results = search_by_text(text_query, top_k)

elif uploaded_image is not None:
    query_img = Image.open(uploaded_image).convert("RGB")
    st.image(query_img, caption="Uploaded Query Image", width=200)
    results = search_by_image(query_img, top_k)

# ---------------------------------
# Display Results
# ---------------------------------
if results is not None:
    cols = st.columns(top_k)
    for col, idx in zip(cols, results):
        with col:
            product = df.iloc[idx]
            img_path = f"data/data/{product['image']}"
            st.image(img_path, width=150)
            st.caption(product["display name"])
            st.text(product["category"])
