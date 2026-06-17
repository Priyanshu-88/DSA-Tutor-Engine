"""
structure_validator.py
Validates that model output contains all required sections.
"""

import re
from typing import Tuple, List


REQUIRED_SECTIONS = [
    "## 📌 ANALYSIS OF USER APPROACH",
    "## 🔨 BRUTE FORCE APPROACH",
    "### Brute Force Code (Python)",
    "### Brute Force Code (Java)",
    "## ⚡ OPTIMAL APPROACH",
    "### Optimal Code (Python)",
    "### Optimal Code (Java)",
    "## ⏱️ COMPLEXITY ANALYSIS",
    "## 💡 KEY INSIGHTS",
    "## 🔁 MERMAID FLOWCHART",
]


def validate_structure(response: str) -> Tuple[bool, List[str]]:
    """
    Check if the response contains all required sections.
    
    Returns:
        (is_valid: bool, missing_sections: List[str])
    """
    missing = []
    
    for section in REQUIRED_SECTIONS:
        # Normalize: strip emojis for fallback check
        clean_section = re.sub(r'[^\w\s#()/]', '', section).strip()
        clean_response = re.sub(r'[^\w\s#()/]', '', response).strip()
        
        if section not in response and clean_section not in clean_response:
            missing.append(section)
    
    is_valid = len(missing) == 0
    return is_valid, missing


def extract_mermaid_code(response: str) -> str:
    """Extract mermaid flowchart code from the response."""
    pattern = r"```mermaid\s*(.*?)```"
    match = re.search(pattern, response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def extract_section(response: str, section_header: str, next_header: str = None) -> str:
    """Extract content of a specific section."""
    start_idx = response.find(section_header)
    if start_idx == -1:
        return ""
    
    start_idx += len(section_header)
    
    if next_header:
        end_idx = response.find(next_header, start_idx)
        if end_idx == -1:
            return response[start_idx:].strip()
        return response[start_idx:end_idx].strip()
    
    return response[start_idx:].strip()


def extract_code_blocks(response: str, language: str = "python") -> List[str]:
    """Extract all code blocks of a given language."""
    pattern = rf"```{language}\s*(.*?)```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    return [m.strip() for m in matches]


def get_validation_report(response: str) -> dict:
    """Get a full validation report."""
    is_valid, missing = validate_structure(response)
    mermaid = extract_mermaid_code(response)
    python_codes = extract_code_blocks(response, "python")
    java_codes = extract_code_blocks(response, "java")
    
    return {
        "is_valid": is_valid,
        "missing_sections": missing,
        "has_mermaid": bool(mermaid),
        "mermaid_code": mermaid,
        "python_code_count": len(python_codes),
        "java_code_count": len(java_codes),
        "python_codes": python_codes,
        "java_codes": java_codes,
        "total_length": len(response),
    }