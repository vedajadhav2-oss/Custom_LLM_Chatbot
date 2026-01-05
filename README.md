# 🤖 Custom LLM Chatbot (Fine-Tuned DistilGPT-2)

This project is a **custom chatbot** built by fine-tuning a **pretrained open-source language model (DistilGPT-2)** using **Hugging Face Transformers** and deploying it with **Gradio**.

The chatbot runs **locally**, requires **no API keys**, and answers questions based on custom training data.

---

## 🚀 Features

- Fine-tuned open-source LLM
- Runs completely offline
- No paid APIs required
- Simple Gradio-based web interface
- Beginner-friendly setup

---

## 🧠 Model Details

- **Base Model:** DistilGPT-2
- **Type:** Transformer-based Language Model
- **Fine-tuning:** Custom text data (`data.txt`)
- **Framework:** PyTorch + Hugging Face Transformers

---

## 🖥️ Hardware Requirements

### Minimum
- **CPU:** Any modern Intel / AMD processor
- **RAM:** 8 GB
- **Storage:** 2 GB free space
- **GPU:** Not required

### Recommended
- **RAM:** 16 GB
- **SSD storage**
- **Optional GPU** for faster training

---

## 💻 Software Requirements

- **Operating System:** Windows / Linux / macOS
- **Python:** 3.9 or later
- **Anaconda:** Recommended
- **VS Code:** Optional

---

## 📦 Python Libraries Used

The following libraries are required:

```txt
torch
transformers
gradio
datasets
accelerate
