# Multimodal Retail Chatbot

A Streamlit-based retail chatbot that uses text, image, and voice inputs to discover products using multimodal AI.

## Features

- **Text Search**: Search products using natural language queries
- **Image Search**: Upload images to find similar products
- **Voice Search**: Use voice input to search for products
- **CLIP Embeddings**: Uses OpenAI's CLIP model for semantic understanding
- **FAISS Index**: Fast similarity search using FAISS

## Requirements

- Python 3.9+
- Virtual environment (venv)

## Installation

1. Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the App

To start the Streamlit app:
```bash
KMP_DUPLICATE_LIB_OK=TRUE streamlit run app.py
```

The app will be available at `http://localhost:8501`

## Project Structure

```
multimodal_chatbot/
├── app.py                    # Main Streamlit application
├── data/
│   ├── data.csv             # Product data
│   └── data/                # Product images
├── image_embeddings.npy      # Pre-computed CLIP embeddings
└── requirements.txt          # Python dependencies
```

## Technologies Used

- **Streamlit**: Web app framework
- **OpenAI CLIP**: Multimodal embeddings
- **OpenAI Whisper**: Speech-to-text
- **FAISS**: Fast similarity search
- **PyTorch**: Deep learning framework
- **Pandas**: Data manipulation
