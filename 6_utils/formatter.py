"""
formatter.py
Formats and cleans LLM responses for display.
"""

import re
from typing import Dict, List


def clean_response(response: str) -> str:
    """Remove artifacts and clean up response text."""
    # Remove special tokens
    response = re.sub(r'<\|im_start\|>.*?<\|im_end\|>', '', response, flags=re.DOTALL)
    response = re.sub(r'<\|.*?\|>', '', response)
    
    # Normalize newlines
    response = re.sub(r'\n{4,}', '\n\n\n', response)
    
    # Fix code block formatting
    response = re.sub(r'```\s*\n\s*```', '', response)
    
    return response.strip()


def extract_sections(response: str) -> Dict[str, str]:
    """
    Parse response into named sections.
    
    Returns:
        Dict mapping section name to content
    """
    sections = {}
    
    patterns = {
        "analysis": r"## 📌 ANALYSIS OF USER APPROACH(.*?)(?=## |$)",
        "brute_force": r"## 🔨 BRUTE FORCE APPROACH(.*?)(?=## ⚡|$)",
        "optimal": r"## ⚡ OPTIMAL APPROACH(.*?)(?=## ⏱️|$)",
        "complexity": r"## ⏱️ COMPLEXITY ANALYSIS(.*?)(?=## 💡|$)",
        "insights": r"## 💡 KEY INSIGHTS(.*?)(?=## 🔁|$)",
        "flowchart": r"## 🔁 MERMAID FLOWCHART(.*?)(?=## |$)",
    }
    
    for key, pattern in patterns.items():
        match = re.search(pattern, response, re.DOTALL)
        if match:
            sections[key] = match.group(1).strip()
        else:
            sections[key] = ""
    
    return sections


def format_for_html(response: str) -> str:
    """
    Basic markdown to HTML conversion for frontend display.
    """
    # Headers
    response = re.sub(r'^## (.*?)$', r'<h2>\1</h2>', response, flags=re.MULTILINE)
    response = re.sub(r'^### (.*?)$', r'<h3>\1</h3>', response, flags=re.MULTILINE)
    
    # Bold
    response = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', response)
    
    # Code blocks (preserve for highlight.js)
    response = re.sub(r'```(\w+)\n(.*?)```', r'<pre><code class="language-\1">\2</code></pre>', response, flags=re.DOTALL)
    
    # Inline code
    response = re.sub(r'`(.*?)`', r'<code>\1</code>', response)
    
    # Bullet points
    response = re.sub(r'^\- (.*?)$', r'<li>\1</li>', response, flags=re.MULTILINE)
    response = re.sub(r'(<li>.*?</li>\n?)+', r'<ul>\g<0></ul>', response, flags=re.DOTALL)
    
    # Paragraphs
    response = re.sub(r'\n\n', '</p><p>', response)
    response = f'<p>{response}</p>'
    
    return response


def format_complexity_table(response: str) -> Dict:
    """Extract complexity values from the response."""
    result = {
        "brute_force_time": "N/A",
        "brute_force_space": "N/A",
        "optimal_time": "N/A",
        "optimal_space": "N/A"
    }
    
    # Try to find table rows
    brute_match = re.search(r'Brute Force.*?O\((.*?)\).*?O\((.*?)\)', response)
    optimal_match = re.search(r'Optimal.*?O\((.*?)\).*?O\((.*?)\)', response)
    
    if brute_match:
        result["brute_force_time"] = f"O({brute_match.group(1)})"
        result["brute_force_space"] = f"O({brute_match.group(2)})"
    
    if optimal_match:
        result["optimal_time"] = f"O({optimal_match.group(1)})"
        result["optimal_space"] = f"O({optimal_match.group(2)})"
    
    return result


def truncate_for_display(text: str, max_chars: int = 500) -> str:
    """Truncate text for preview display."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...\n[truncated]"