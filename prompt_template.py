# 2_model/prompt_template.py

SYSTEM_PROMPT = """You are a DSA expert. Always respond using EXACTLY these section headers in this order. Never skip any section."""


def build_prompt(problem: str, user_approach: str = "", language: str = "en") -> str:
    approach_text = f"\nUser's approach: {user_approach}" if user_approach.strip() else "\nNo approach provided."

    prompt = "Solve this DSA problem. You MUST include ALL sections below in your response.\n\n"
    prompt += f"Problem: {problem}"
    prompt += approach_text
    prompt += "\n\n"
    prompt += "## 📌 ANALYSIS OF USER APPROACH\n"
    prompt += "[Write your analysis here]\n\n"
    prompt += "## 🔨 BRUTE FORCE APPROACH\n"
    prompt += "[Explain brute force approach]\n\n"
    prompt += "### Brute Force Code (Python)\n"
    prompt += "[Write Python brute force code]\n\n"
    prompt += "### Brute Force Code (Java)\n"
    prompt += "[Write Java brute force code]\n\n"
    prompt += "## ⚡ OPTIMAL APPROACH\n"
    prompt += "[Explain optimal approach]\n\n"
    prompt += "### Optimal Code (Python)\n"
    prompt += "[Write Python optimal code]\n\n"
    prompt += "### Optimal Code (Java)\n"
    prompt += "[Write Java optimal code]\n\n"
    prompt += "## ⏱️ COMPLEXITY ANALYSIS\n"
    prompt += "| Approach | Time Complexity | Space Complexity |\n"
    prompt += "|----------|----------------|------------------|\n"
    prompt += "| Brute Force | O(?) | O(?) |\n"
    prompt += "| Optimal | O(?) | O(?) |\n\n"
    prompt += "## 💡 KEY INSIGHTS\n"
    prompt += "- [insight 1]\n"
    prompt += "- [insight 2]\n"
    prompt += "- [insight 3]\n\n"
    prompt += "## 🔁 MERMAID FLOWCHART\n"
    prompt += "graph TD\n"
    prompt += "    A([Start]) --> B[Initialize]\n"
    prompt += "    B --> C{Condition?}\n"
    prompt += "    C -->|Yes| D[Process]\n"
    prompt += "    C -->|No| E[Return]\n"
    prompt += "    D --> F([End])\n"

    return prompt


def get_system_prompt() -> str:
    return SYSTEM_PROMPT


def build_training_text(problem: str, user_approach: str, structured_response: str) -> str:
    user_content = build_prompt(problem, user_approach)
    text = "<|im_start|>system\n"
    text += SYSTEM_PROMPT + "<|im_end|>\n"
    text += "<|im_start|>user\n"
    text += user_content + "<|im_end|>\n"
    text += "<|im_start|>assistant\n"
    text += structured_response + "<|im_end|>"
    return text