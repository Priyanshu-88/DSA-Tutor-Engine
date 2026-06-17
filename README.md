# DSA Tutor Engine 🚀

**A Hybrid DSA Tutor and Coding Environment powered by Qwen2.5-Coder & SQLite**

An advanced, interactive platform that helps students learn Data Structures & Algorithms (DSA) through personalized tutor feedback. It features a hybrid AI architecture combining LLM approach analysis with a verified DSA library, an interactive code sandbox supporting multiple languages (Python, JS, Java, C++), flowcharts, user authentication, and mistake tracking.

---

## 📁 Project Architecture

```text
DSA-LLM-ENGINE/
├── 1_data/          # Datasets + user file uploads
├── 2_model/         # Inference engine, model loaders, model adapter configs
├── 3_notebooks/     # Training and fine-tuning notebooks
├── 4_frontend/      # Pure HTML/CSS/JS user interface (no heavy frameworks)
├── 5_outputs/       # Saved responses, flowchart exports, and JSON metrics
├── 6_utils/         # Language processing, OCR wrappers, helpers
├── auth/            # JWT authentication, mistake tracking, SQLite database modules
└── config/          # Global configuration (YAML format)
```

---

## ✨ Features

- 🧠 **Smart AI Tutor Feedback**: Analyzes student approaches using the `Qwen2.5-Coder-1.5B-Instruct` model. It points out what is correct, what is incorrect with counter-examples, and suggests key insights.
- ⚡ **Resource-Efficient Hybrid Design**: The AI model is invoked once for feedback, while full solutions, Mermaid.js flowcharts, complexity details, and optimal code templates are loaded from a high-quality local content library. Runs smoothly on consumer GPUs (e.g., RTX 3050 4GB) or CPU.
- 💻 **Interactive Code Sandbox**: Write and execute solution code directly inside the browser. Currently supports sandboxed subprocess execution for:
  - Python
  - JavaScript (Node.js)
  - C++ (g++)
  - Java
- 🔒 **User Authentication & Mistakes Tracking**:
  - Secure JWT Bearer token-based registration & login.
  - Mistake detection engine: parses student errors, classifies them, and automatically stores them in a local SQLite database for revision.
- 📁 **Rich Document Uploads**: Supports uploading problem statements in PDF, DOCX, and Text formats, plus OCR extraction using Tesseract OCR.
- 🌍 **Multi-language Translation**: Real-time translation of tutor feedback into English, Hindi, Tamil, French, and German.

---

## ⚙️ Local Setup Guide

### Prerequisites
- Python 3.10 / 3.11 / 3.12
- (Optional) NVIDIA GPU with CUDA support for faster AI inference.

### Step 1: Clone and Prepare Workspace
```bash
git clone https://github.com/your-username/dsa-llm-engine.git
cd dsa-llm-engine
```

### Step 2: Set up Virtual Environment & Install PyTorch
Create a virtual environment named `venv` and activate it:
```powershell
# Windows
python -m venv venv
.\venv\Scripts\activate
```
Install PyTorch with CUDA 12.1 runtime support (highly recommended for Windows):
```powershell
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 torchaudio==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```
*Note: If running on CPU only, simply install PyTorch via standard pip: `pip install torch`.*

### Step 3: Install Dependencies
Install the remaining packages, database drivers, and authentication helpers:
```powershell
pip install -r 2_model/requirements.txt flask_jwt_extended pymongo bcrypt
```

### Step 4: Run the Server
Launch the Flask API server using the included script:
```powershell
.\start.bat
```
The script runs the main API server locally. On its first run, it will automatically download `Qwen2.5-Coder-1.5B-Instruct` from Hugging Face (~3 GB) and initialize the local SQLite database (`dsa_llm_engine.db`).

Open your browser and navigate to **[http://localhost:5000](http://localhost:5000)** to launch the user interface.

---

## 🛠️ GitHub Repository Checklist

When committing to GitHub, ensure you upload **only source code and configurations**. The pre-configured `.gitignore` will automatically exclude large binary/generated files.

### 🚫 Files Excluded (via `.gitignore`)
- `venv/` (Virtual environment packages)
- `dsa_llm_engine.db` (Local database file containing user records)
- `2_model/saved_model/*.safetensors` (Local fine-tuned weights/adapters)
- `5_outputs/` (Saved markdown reports and flowchart images)
- `1_data/uploads/` (User uploaded PDFs and DOCX files)
- `*.log` (Execution and server logs)

### ✅ Files to Commit
- All python modules (`run_server.py`, `2_model/`, `auth/`, `6_utils/`)
- Frontend files (`4_frontend/`)
- Configuration directory (`config/`)
- Setup files (`setup_project.py`, `.gitignore`, `start.bat`)
- Documentation (`README.md`)
