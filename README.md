---
title: RAG QA System
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# 📘 RAG Question Answering System

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Vanshcc/qa-rag-mysql)

A **Retrieval-Augmented Generation (RAG)** based Question Answering system built using **FastAPI**, **Hugging Face embeddings**, **MySQL**, and a **free GenAI LLM API**.  
The system answers questions **strictly based on provided documents**, includes **evidence and confidence**, and prevents hallucination.

---

## 🚀 Features

- 📄 Upload plain text documents (`.txt`)
- 🧠 Semantic chunking (not line-based)
- 🔍 Embedding-based retrieval using Hugging Face
- 🤖 GenAI-based answer generation
- 📊 Confidence score computation
- 📌 Evidence-backed responses
- 🚫 Hallucination prevention
- ⚡ FastAPI-based REST API

---

## ☁️ Deploying to Hugging Face Spaces

This project is ready for deployment on **Hugging Face Spaces** (Docker SDK).

### 🛠️ Setup
1.  **Create a New Space**: Select **Docker** as the SDK.
2.  **Upload Code**: Push the contents of this repository to the Space.
3.  **Configure Secrets**:
    *   Go to **Settings** > **Variables and secrets**.
    *   Add the following **Secrets**:
        *   `HF_API_KEY`: Your Hugging Face API Token.
        *   `MYSQL_HOST`: Hostname of your external MySQL database.
        *   `MYSQL_PORT`: Port of your external MySQL database (e.g., 13398).
        *   `MYSQL_USER`: Database username.
        *   `MYSQL_PASSWORD`: Database password.
        *   `MYSQL_DB`: Database name (e.g., `defaultdb` or `ragdb`).

> **Note**: Hugging Face Spaces cannot host the MySQL database itself. You must use an external provider (e.g., AWS RDS, Aiven, or a self-hosted VPS).
