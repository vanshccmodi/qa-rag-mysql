#!/bin/bash

# Start FastAPI backend in the background
echo "Starting FastAPI backend..."
uvicorn main:app --host 0.0.0.0 --port 8000 &

# Wait for 5 seconds to allow uvicorn to initialize
sleep 5

# Start Streamlit frontend in the foreground on port 7860 (required by HF Spaces)
echo "Starting Streamlit frontend..."
streamlit run streamlit_app.py --server.port 7860 --server.address 0.0.0.0
