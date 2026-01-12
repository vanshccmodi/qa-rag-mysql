#!/bin/bash

# Start FastAPI backend in the background
uvicorn main:app --host 0.0.0.0 --port 8000 &

# Start Streamlit frontend in the foreground on port 7860 (required by HF Spaces)
streamlit run streamlit_app.py --server.port 7860 --server.address 0.0.0.0
