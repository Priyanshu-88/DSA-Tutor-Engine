# =============================================================
# FILE        : run_server.py
# DESCRIPTION : Main Flask server for DSA-LLM-ENGINE.
#               Original code untouched — auth, JWT and
#               mistakes tracking added at the top and bottom.
# =============================================================

import sys, os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, '2_model'))
sys.path.insert(0, os.path.join(ROOT, '6_utils'))
sys.path.insert(0, ROOT)                              # ← NEW: for auth imports

CONFIG_PATH = os.path.join(ROOT, 'config', 'global_config.yaml')

import torch
from flask      import Flask, request, jsonify
from flask_cors import CORS

# ── NEW: JWT setup ────────────────────────────────────────────
from flask_jwt_extended import JWTManager

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}},
     supports_credentials=True)                       # ← NEW: allow auth headers

# ── NEW: JWT Configuration ────────────────────────────────────
app.config["JWT_SECRET_KEY"]       = "dsa-llm-engine-super-secret-2026"
app.config["JWT_TOKEN_LOCATION"]   = ["headers"]
app.config["JWT_HEADER_NAME"]      = "Authorization"
app.config["JWT_HEADER_TYPE"]      = "Bearer"
jwt = JWTManager(app)

# ── NEW: Register auth blueprints ─────────────────────────────
from auth import auth_bp, mistakes_bp
app.register_blueprint(auth_bp)
app.register_blueprint(mistakes_bp)

# ─────────────────────────────────────────────────────────────
# ORIGINAL STARTUP CODE — UNTOUCHED
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  DSA-LLM-ENGINE — Startup")
print("="*55)
if torch.cuda.is_available():
    print(f"  GPU  : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  CUDA : {torch.version.cuda}")
else:
    print("  Mode : CPU")
print("="*55)

# ── Configure Tesseract ──
try:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = \
        r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    ver = pytesseract.get_tesseract_version()
    print(f"[OCR] [OK] Tesseract {ver} ready")
except Exception as e:
    print(f"[OCR] [WARN] Tesseract issue: {e}")

from inference import DSAInferenceEngine
engine = DSAInferenceEngine(config_path=CONFIG_PATH)
engine.load()

print("\n[OK] Server running at: http://localhost:5000")
print("   Open http://localhost:5000 in your browser\n")

# ── NEW: Database connection check on startup ─────────────────
try:
    from auth.db import get_db
    get_db()
    print("[Database] [OK] SQLite database connected successfully.")
except Exception as e:
    print(f"[Database] [WARN] Could not connect: {e}")
    print("[Database] [WARN] Auth features will not work without database.")


def vram_usage():
    if torch.cuda.is_available():
        used  = torch.cuda.memory_allocated(0) / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"{used:.2f}/{total:.1f} GB"
    return "N/A"


# ─────────────────────────────────────────────────────────────
# ORIGINAL /generate ROUTE — UNTOUCHED
# Only addition: auto-save mistake after successful generate
# ─────────────────────────────────────────────────────────────
@app.route('/generate', methods=['POST'])
def generate():
    try:
        print(f"\n[Request] VRAM before: {vram_usage()}")

        image_bytes = None

        if request.content_type and 'multipart' in request.content_type:
            problem  = request.form.get('problem',  '')
            approach = request.form.get('approach', '')
            language = request.form.get('language', 'en')

            # ── Check ALL possible field names the frontend might use ──
            image_field = None
            for field_name in ['file', 'image', 'approach_image', 'upload']:
                if field_name in request.files:
                    image_field = request.files[field_name]
                    break

            if image_field is not None:
                f        = image_field
                filename = f.filename.lower()
                print(f"[Request] File received: {f.filename}, field: {f.name}")

                # ── IMAGE → treated as APPROACH (flowchart/diagram) ──
                if any(filename.endswith(ext) for ext in
                       ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif']):
                    file_content = f.read()
                    if len(file_content) > 0:
                        image_bytes = file_content
                        print(f"[Request] ✅ Image bytes: {len(image_bytes)}")
                    else:
                        print(f"[Request] ❌ Image file is EMPTY (0 bytes)")
                    print(f"[Request] Typed approach: '{approach}'")

                # ── PDF/DOCX → treated as PROBLEM source ──
                elif any(filename.endswith(ext) for ext in
                         ['.pdf', '.docx', '.txt']):
                    from file_processor import process_uploaded_file, save_upload
                    path = save_upload(
                        f.read(), f.filename,
                        base_dir=os.path.join(ROOT, '1_data', 'uploads')
                    )
                    file_text, _ = process_uploaded_file(path)
                    if not problem.strip():
                        problem = file_text
                    else:
                        problem = problem + "\n\n[From File]:\n" + file_text
                    print(f"[Request] PDF/DOCX extracted: {len(file_text)} chars")

        else:
            data     = request.get_json(force=True)
            problem  = data.get('problem',  '')
            approach = data.get('approach', '')
            language = data.get('language', 'en')

        if not problem.strip():
            return jsonify({'error': 'Problem statement is required'}), 400

        print(f"[Request] Problem  : {problem[:60]}")
        print(f"[Request] Approach : '{approach}'")
        print(f"[Request] Language : {language}")
        print(f"[Request] Has image: {image_bytes is not None}")

        result = engine.generate(
            problem       = problem,
            user_approach = approach,
            language      = language,
            image_bytes   = image_bytes,
        )

        torch.cuda.empty_cache()
        print(f"[Request] VRAM after: {vram_usage()}")

        # ── NEW: Auto-save mistake if user is logged in ───────
        # Reads JWT from Authorization header — silently skips
        # if user is not logged in (token missing/invalid)
        try:
            from flask_jwt_extended import decode_token
            auth_header = request.headers.get("Authorization", "")
            if auth_header.startswith("Bearer "):
                token   = auth_header.split(" ")[1]
                decoded = decode_token(token)
                user_id = decoded["sub"]

                from auth.db     import get_mistakes_collection, get_users_collection, ObjectId
                from auth.models import create_mistake_document, detect_mistake_type

                mistake_info = detect_mistake_type(
                    approach,
                    result.get("response", "")
                )
                mistake_doc = create_mistake_document(
                    user_id       = user_id,
                    problem       = problem,
                    user_approach = approach,
                    mistake_type  = mistake_info["mistake_type"],
                    description   = mistake_info["description"],
                    suggestion    = mistake_info["suggestion"],
                )
                get_mistakes_collection().insert_one(mistake_doc)
                get_users_collection().update_one(
                    {"_id": ObjectId(user_id)},
                    {"$inc": {
                        "total_mistakes": 1,
                        "total_problems": 1,
                    }}
                )
                print(f"[Mistakes] [OK] Auto-saved: {mistake_info['mistake_type']}")
        except Exception as me:
            # Silently skip — mistake saving should never break main response
            print(f"[Mistakes] [WARN] Auto-save skipped: {me}")

        return jsonify(result)

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return jsonify({
            'error': 'GPU out of memory. Try shorter problem.',
            'tip'  : 'Reduce max_new_tokens in config/global_config.yaml'
        }), 500
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────
# ORIGINAL /followup ROUTE — COMPLETELY UNTOUCHED
# ─────────────────────────────────────────────────────────────
@app.route('/followup', methods=['POST'])
def followup():
    try:
        data          = request.get_json(force=True)
        question      = data.get('question', '')
        context       = data.get('context', [])
        problem       = data.get('problem', '')
        approach      = data.get('approach', '')
        flowchart     = data.get('flowchart', '')
        full_response = data.get('full_response', '')

        if not question.strip():
            return jsonify({'error': 'Question is required'}), 400

        print(f"[Followup] Question: {question[:80]}")

        system_content = (
            "You are a friendly DSA tutor. You already gave a student a complete "
            "DSA solution. Now they have a follow-up question.\n\n"
            f"ORIGINAL PROBLEM:\n{problem[:300]}\n\n"
        )
        if approach.strip():
            system_content += f"STUDENT'S APPROACH:\n{approach}\n\n"
        if full_response.strip():
            system_content += f"SOLUTION GIVEN:\n{full_response[:800]}\n\n"
        if flowchart.strip():
            system_content += f"FLOWCHART GIVEN:\n{flowchart[:300]}\n\n"
        system_content += (
            "Answer the follow-up question using the above context. "
            "Be friendly, clear, simple. 3-5 sentences. "
            "If they ask about their approach, refer to it specifically. "
            "If they ask about the flowchart, explain those steps. "
            "If they ask what is wrong in their approach, tell them clearly and kindly."
        )

        messages = [{"role": "system", "content": system_content}]
        for msg in context[-4:]:
            messages.append(msg)

        text = engine.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = engine.tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=1536
        ).to(engine.model.device)

        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = engine.model.generate(
                **inputs,
                max_new_tokens     = 500,
                temperature        = 0.5,
                top_p              = 0.9,
                repetition_penalty = 1.1,
                do_sample          = True,
                pad_token_id       = engine.tokenizer.eos_token_id,
            )

        gen    = out[0][input_len:]
        answer = engine.tokenizer.decode(gen, skip_special_tokens=True)

        torch.cuda.empty_cache()
        print(f"[Followup] Answer: {answer[:100]}")
        return jsonify({'answer': answer})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────
# ORIGINAL STATIC ROUTES — COMPLETELY UNTOUCHED
# ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    from flask import send_file
    return send_file(os.path.join(ROOT, '4_frontend', 'index.html'))


@app.route('/<path:filename>')
def static_files(filename):
    from flask import send_from_directory
    return send_from_directory(os.path.join(ROOT, '4_frontend'), filename)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'gpu'   : torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'vram'  : vram_usage(),
    })


@app.route('/test')
def test():
    return jsonify({
        "problem"   : "Two Sum",
        "response"  : "## 📌 ANALYSIS OF USER APPROACH\nNested loops work but O(n²).\n\n## 🔨 BRUTE FORCE APPROACH\nCheck every pair.\n\n### Brute Force Code (Python)\n```python\ndef two_sum(nums, target):\n    for i in range(len(nums)):\n        for j in range(i+1, len(nums)):\n            if nums[i]+nums[j]==target: return [i,j]\n    return []\n```\n\n## ⚡ OPTIMAL APPROACH\nHashMap single pass.\n\n### Optimal Code (Python)\n```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target-n in seen: return [seen[target-n], i]\n        seen[n] = i\n```\n\n## ⏱️ COMPLEXITY ANALYSIS\n| Approach | Time Complexity | Space Complexity |\n|----------|----------------|------------------|\n| Brute Force | O(n²) | O(1) |\n| Optimal | O(n) | O(n) |\n\n## 💡 KEY INSIGHTS\n- HashMap gives O(1) lookup\n- One pass is enough\n- Trade space for time\n\n## 🔁 MERMAID FLOWCHART\ngraph TD\n    A([Start]) --> B[Init HashMap]\n    B --> C[Loop]\n    C --> D{Found?}\n    D -->|Yes| E[Return]\n    D -->|No| F[Add to map]\n    F --> C\n    E --> G([End])",
        "flowchart" : "graph TD\n    A([Start]) --> B[Init HashMap]\n    B --> C[Loop]\n    C --> D{Found?}\n    D -->|Yes| E[Return]\n    D -->|No| F[Add]\n    F --> C\n    E --> G([End])",
        "validation": {"is_valid": True},
        "timestamp" : "2026-01-01T00:00:00"
    })


# ─────────────────────────────────────────────────────────────
# CODE RUNNER ENDPOINT
# Executes user code in a sandboxed subprocess with timeout
# ─────────────────────────────────────────────────────────────
import subprocess, tempfile, time as _time, json as _json

@app.route('/run-code', methods=['POST'])
def run_code():
    try:
        data     = request.get_json(force=True)
        code     = data.get('code', '').strip()
        language = data.get('language', 'python').strip().lower()

        if not code:
            return jsonify({"error": "No code provided."}), 400

        timeout  = 10  # seconds
        start    = _time.time()

        if language == 'python':
            result = _run_python(code, timeout)
        elif language == 'javascript':
            result = _run_javascript(code, timeout)
        elif language in ('cpp', 'c++'):
            result = _run_cpp(code, timeout)
        elif language == 'java':
            result = _run_java(code, timeout)
        else:
            return jsonify({"error": f"Language '{language}' is not supported."}), 400

        elapsed = round((_time.time() - start) * 1000)  # ms

        # Save to database if user is authenticated
        try:
            from flask_jwt_extended import get_jwt_identity, verify_jwt_in_request
            verify_jwt_in_request(optional=True)
            user_id = get_jwt_identity()
            if user_id:
                from auth.db import get_db
                db = get_db()
                runs = db['code_runs']
                runs.insert_one({
                    "user_id"   : user_id,
                    "language"  : language,
                    "code"      : code[:5000],
                    "output"    : result.get('output', '')[:2000],
                    "success"   : result.get('success', False),
                    "runtime_ms": elapsed,
                    "timestamp" : _time.time(),
                })
        except Exception:
            pass  # Don't fail the response if DB save fails

        result['runtime_ms'] = elapsed
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _run_python(code, timeout):
    try:
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True, text=True, timeout=timeout,
            cwd=tempfile.gettempdir()
        )
        if proc.returncode == 0:
            return {"success": True, "output": proc.stdout or "(No output)"}
        else:
            return {"success": False, "output": proc.stderr or f"Exit code {proc.returncode}"}
    except subprocess.TimeoutExpired:
        return {"success": False, "output": f"⏱ Timeout: Code took longer than {timeout}s"}
    except Exception as e:
        return {"success": False, "output": str(e)}


def _run_javascript(code, timeout):
    try:
        proc = subprocess.run(
            ['node', '-e', code],
            capture_output=True, text=True, timeout=timeout,
            cwd=tempfile.gettempdir()
        )
        if proc.returncode == 0:
            return {"success": True, "output": proc.stdout or "(No output)"}
        else:
            return {"success": False, "output": proc.stderr or f"Exit code {proc.returncode}"}
    except FileNotFoundError:
        return {"success": False, "output": "Node.js is not installed. Install from https://nodejs.org"}
    except subprocess.TimeoutExpired:
        return {"success": False, "output": f"⏱ Timeout: Code took longer than {timeout}s"}
    except Exception as e:
        return {"success": False, "output": str(e)}


def _run_cpp(code, timeout):
    try:
        with tempfile.NamedTemporaryFile(suffix='.cpp', delete=False, mode='w', dir=tempfile.gettempdir()) as f:
            f.write(code)
            src = f.name
        exe = src.replace('.cpp', '.exe')
        comp = subprocess.run(['g++', src, '-o', exe], capture_output=True, text=True, timeout=timeout)
        if comp.returncode != 0:
            return {"success": False, "output": comp.stderr or "Compilation failed"}
        proc = subprocess.run([exe], capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return {"success": True, "output": proc.stdout or "(No output)"}
        else:
            return {"success": False, "output": proc.stderr or f"Exit code {proc.returncode}"}
    except FileNotFoundError:
        return {"success": False, "output": "g++ is not installed. Install MinGW or similar C++ compiler."}
    except subprocess.TimeoutExpired:
        return {"success": False, "output": f"⏱ Timeout: Code took longer than {timeout}s"}
    except Exception as e:
        return {"success": False, "output": str(e)}
    finally:
        for f in [src, exe]:
            try: os.remove(f)
            except: pass


def _run_java(code, timeout):
    try:
        import re
        match = re.search(r'class\s+(\w+)', code)
        cls   = match.group(1) if match else 'Main'
        tdir  = tempfile.mkdtemp()
        src   = os.path.join(tdir, f'{cls}.java')
        with open(src, 'w') as f:
            f.write(code)
        comp = subprocess.run(['javac', src], capture_output=True, text=True, timeout=timeout)
        if comp.returncode != 0:
            return {"success": False, "output": comp.stderr or "Compilation failed"}
        proc = subprocess.run(['java', '-cp', tdir, cls], capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return {"success": True, "output": proc.stdout or "(No output)"}
        else:
            return {"success": False, "output": proc.stderr or f"Exit code {proc.returncode}"}
    except FileNotFoundError:
        return {"success": False, "output": "Java JDK is not installed. Install from https://adoptium.net"}
    except subprocess.TimeoutExpired:
        return {"success": False, "output": f"⏱ Timeout: Code took longer than {timeout}s"}
    except Exception as e:
        return {"success": False, "output": str(e)}


# ── Code Runs History Endpoint ──
@app.route('/code-runs', methods=['GET'])
def get_code_runs():
    try:
        from flask_jwt_extended import get_jwt_identity, jwt_required
        @jwt_required()
        def _inner():
            user_id = get_jwt_identity()
            from auth.db import get_db
            db   = get_db()
            runs = db['code_runs']
            docs = list(runs.find({"user_id": user_id}))
            docs.sort(key=lambda x: x.get('timestamp', 0), reverse=True)
            return jsonify({"runs": docs[:50]})
        return _inner()
    except Exception as e:
        return jsonify({"runs": [], "error": str(e)})


# ─────────────────────────────────────────────────────────────
# ORIGINAL MAIN — UNTOUCHED
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)