"""
flowchart_generator.py
Extracts and generates both brute force and optimal
Mermaid flowcharts from LLM response.
"""

import re
from typing import List, Dict, Optional


def sanitize_label(text: str) -> str:
    """Sanitize node labels for Mermaid compatibility."""
    text = text.strip()
    text = re.sub(r'[<>{}|]', '', text)
    text = text.replace('"', "'")
    if len(text) > 50:
        text = text[:47] + "..."
    return text


def validate_mermaid(code: str) -> bool:
    """Basic validation of mermaid code."""
    code = code.strip()
    if not code.startswith("graph"):
        return False
    if "-->" not in code:
        return False
    lines = [l.strip() for l in code.split("\n") if l.strip()]
    return len(lines) >= 3


def wrap_mermaid(code: str) -> str:
    """Wrap mermaid code in markdown fences."""
    return f"```mermaid\n{code}\n```"


def detect_technique(text: str) -> str:
    """Detect the algorithm technique from response text."""
    text_lower = text.lower()
    if "sliding window" in text_lower:
        return "sliding_window"
    elif "two pointer" in text_lower or "two-pointer" in text_lower:
        return "two_pointer"
    elif "binary search" in text_lower:
        return "binary_search"
    elif "hashmap" in text_lower or "hash map" in text_lower:
        return "hashmap"
    elif "bfs" in text_lower or "breadth first" in text_lower:
        return "bfs"
    elif "dfs" in text_lower or "depth first" in text_lower:
        return "dfs"
    elif "dynamic programming" in text_lower or " dp " in text_lower:
        return "dp"
    return "two_pointer"


# ─────────────────────────────────────────────────────────
#  FALLBACK TEMPLATES
# ─────────────────────────────────────────────────────────

def _fallback_brute_force(problem_type: str = "array") -> str:
    templates = {
        "array": """graph TD
    A([Start]) --> B[i = 0]
    B --> C{i < n?}
    C -->|No| Z[Return empty]
    C -->|Yes| D[j = i + 1]
    D --> E{j < n?}
    E -->|No| F[i = i + 1]
    F --> C
    E -->|Yes| G{Condition met for i and j?}
    G -->|Yes| H[Return result]
    G -->|No| I[j = j + 1]
    I --> E
    H --> END([End])
    Z --> END""",

        "string": """graph TD
    A([Start]) --> B[i = 0]
    B --> C{i < len?}
    C -->|No| Z[Return result]
    C -->|Yes| D[j = i + 1]
    D --> E{j <= len?}
    E -->|No| F[i = i + 1]
    F --> C
    E -->|Yes| G[Get substring i to j]
    G --> H{Valid substring?}
    H -->|Yes| I[Update result]
    H -->|No| J[j = j + 1]
    I --> J
    J --> E
    Z --> END([End])""",

        "dp": """graph TD
    A([Start]) --> B[Init DP table with base cases]
    B --> C[i = 1]
    C --> D{i <= n?}
    D -->|No| Z[Return dp answer]
    D -->|Yes| E[Compute dp_i from previous states]
    E --> F[i = i + 1]
    F --> D
    Z --> END([End])"""
    }
    return templates.get(problem_type, templates["array"])


def _fallback_optimal(technique: str = "two_pointer") -> str:
    templates = {
        "hashmap": """graph TD
    A([Start]) --> B[Init HashMap seen = empty]
    B --> C[i = 0]
    C --> D{i < n?}
    D -->|No| Z[Return empty]
    D -->|Yes| E[comp = target - nums_i]
    E --> F{comp in seen?}
    F -->|Yes| G[Return seen_comp and i]
    F -->|No| H[seen_nums_i = i]
    H --> I[i = i + 1]
    I --> D
    G --> END([End])
    Z --> END""",

        "two_pointer": """graph TD
    A([Start]) --> B[Sort array]
    B --> C[left = 0, right = n - 1]
    C --> D{left < right?}
    D -->|No| Z[Return not found]
    D -->|Yes| E{sum == target?}
    E -->|Yes| F[Return left and right]
    E -->|Too small| G[left = left + 1]
    E -->|Too large| H[right = right - 1]
    G --> D
    H --> D
    F --> END([End])
    Z --> END""",

        "sliding_window": """graph TD
    A([Start]) --> B[left = 0, right = 0]
    B --> C{right < n?}
    C -->|No| Z[Return result]
    C -->|Yes| D[Add nums_right to window]
    D --> E{Window invalid?}
    E -->|Yes| F[Remove nums_left, left = left + 1]
    F --> E
    E -->|No| G[Update result]
    G --> H[right = right + 1]
    H --> C
    Z --> END([End])""",

        "binary_search": """graph TD
    A([Start]) --> B[low = 0, high = n - 1]
    B --> C{low <= high?}
    C -->|No| Z[Return -1]
    C -->|Yes| D[mid = low + high divided by 2]
    D --> E{arr_mid == target?}
    E -->|Yes| F[Return mid]
    E -->|Too small| G[low = mid + 1]
    E -->|Too large| H[high = mid - 1]
    G --> C
    H --> C
    F --> END([End])
    Z --> END""",

        "bfs": """graph TD
    A([Start]) --> B[Enqueue source, mark visited]
    B --> C{Queue empty?}
    C -->|Yes| Z[Return not found]
    C -->|No| D[Dequeue node u]
    D --> E{u == target?}
    E -->|Yes| F[Return path]
    E -->|No| G[For each neighbor v of u]
    G --> H{v visited?}
    H -->|No| I[Mark visited, enqueue v]
    H -->|Yes| J[Skip]
    I --> C
    J --> G
    F --> END([End])
    Z --> END""",

        "dfs": """graph TD
    A([Start]) --> B[Call DFS on source]
    B --> C{Node visited?}
    C -->|Yes| D[Backtrack]
    C -->|No| E[Mark visited]
    E --> F{Goal reached?}
    F -->|Yes| G[Return result]
    F -->|No| H[Recurse on neighbors]
    H --> C
    D --> END([End])
    G --> END""",

        "dp": """graph TD
    A([Start]) --> B[Init DP table]
    B --> C[Set base cases]
    C --> D[i = 1]
    D --> E{i <= n?}
    E -->|No| Z[Return dp answer]
    E -->|Yes| F[Compute dp_i]
    F --> G[i = i + 1]
    G --> E
    Z --> END([End])"""
    }
    return templates.get(technique, templates["two_pointer"])


def generate_brute_force_flowchart(problem_type: str = "array") -> str:
    return _fallback_brute_force(problem_type)


def generate_optimal_flowchart(technique: str = "two_pointer") -> str:
    return _fallback_optimal(technique)


# ─────────────────────────────────────────────────────────
#  MAIN EXTRACTION FUNCTION
# ─────────────────────────────────────────────────────────

def extract_both_flowcharts(llm_response: str) -> Dict[str, str]:
    """
    Extract BOTH brute force and optimal flowcharts from LLM response.
    Falls back to generated templates if not found.

    Returns:
        Dict with keys 'brute_force' and 'optimal'
    """

    # ── Find all mermaid blocks in the response ──
    pattern = r"```mermaid\s*(graph\s+(?:TD|LR|BT|RL).*?)```"
    all_matches = re.findall(pattern, llm_response, re.DOTALL | re.IGNORECASE)

    print(f"[Flowchart] Found {len(all_matches)} mermaid blocks in response")

    brute_chart  = None
    optimal_chart = None

    if len(all_matches) >= 2:
        # ── Two blocks found: first = brute force, second = optimal ──
        brute_chart  = all_matches[0].strip()
        optimal_chart = all_matches[1].strip()
        print("[Flowchart] ✅ Extracted both brute force and optimal flowcharts")

    elif len(all_matches) == 1:
        # ── One block found: check which one it is ──
        chart = all_matches[0].strip()
        print("[Flowchart] ⚠ Only one mermaid block found")

        # Try to figure out if it is brute or optimal
        response_lower = llm_response.lower()
        brute_section_pos   = _find_section_pos(llm_response, [
            "BRUTE FORCE FLOWCHART", "brute force flowchart",
            "BRUTE FLOWCHART", "brute flowchart"
        ])
        optimal_section_pos = _find_section_pos(llm_response, [
            "OPTIMAL FLOWCHART", "optimal flowchart",
            "OPTIMIZED FLOWCHART", "optimized flowchart"
        ])

        chart_pos = llm_response.find("```mermaid")

        if brute_section_pos != -1 and optimal_section_pos != -1:
            # Both sections exist but only one chart was generated
            if abs(chart_pos - brute_section_pos) < abs(chart_pos - optimal_section_pos):
                brute_chart = chart
            else:
                optimal_chart = chart
        else:
            # Can't tell — use as optimal
            optimal_chart = chart

    # ── Validate and fall back if needed ──
    technique    = detect_technique(llm_response)
    problem_type = _detect_problem_type(llm_response)

    if not brute_chart or not validate_mermaid(brute_chart):
        print(f"[Flowchart] Using fallback brute force template ({problem_type})")
        brute_chart = _fallback_brute_force(problem_type)

    if not optimal_chart or not validate_mermaid(optimal_chart):
        print(f"[Flowchart] Using fallback optimal template ({technique})")
        optimal_chart = _fallback_optimal(technique)

    return {
        "brute_force": brute_chart,
        "optimal"    : optimal_chart
    }


def extract_or_generate_flowchart(llm_response: str,
                                   fallback_technique: str = "two_pointer") -> str:
    """
    Legacy single-flowchart function.
    Now returns BOTH charts joined with a separator so frontend can split them.
    Format: <brute_force_chart>|||<optimal_chart>
    """
    both = extract_both_flowcharts(llm_response)
    return both["brute_force"] + "\n|||OPTIMAL|||\n" + both["optimal"]


# ─────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────

def _find_section_pos(text: str, keywords: list) -> int:
    """Find the position of the first matching keyword in text."""
    for kw in keywords:
        pos = text.find(kw)
        if pos != -1:
            return pos
    return -1


def _detect_problem_type(text: str) -> str:
    """Detect problem type from response text."""
    text_lower = text.lower()
    if "substring" in text_lower or "string" in text_lower:
        return "string"
    elif "dp" in text_lower or "dynamic programming" in text_lower:
        return "dp"
    return "array"


def generate_combined_flowchart(
    problem_type: str = "array",
    technique: str    = "two_pointer"
) -> Dict[str, str]:
    """Generate both brute force and optimal flowcharts as fallback."""
    return {
        "brute_force": _fallback_brute_force(problem_type),
        "optimal"    : _fallback_optimal(technique)
    }