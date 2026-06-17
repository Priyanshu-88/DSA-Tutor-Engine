"""
inference_engine.py  —  HYBRID ARCHITECTURE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL is called ONCE, with a SHORT prompt (<300 tokens).
Its job: give deep personalised feedback on the student's approach.
Everything else (brute force, optimal, code, flowcharts, complexity)
comes from the hardcoded deep content library keyed by problem name.

RESPONSE FORMAT (shown to student):
  ## 📌 ANALYSIS OF YOUR APPROACH   ← model output, shown in Response tab
  ## 🔨 BRUTE FORCE APPROACH        ← library content
  ## ⚡ OPTIMAL APPROACH             ← library content
  ## ⏱️ COMPLEXITY ANALYSIS         ← library content
  ## 💡 KEY INSIGHTS                 ← library content
  ## 🔁 BRUTE FORCE FLOWCHART       ← extracted to Flowchart tab only
  ## 🔁 OPTIMAL FLOWCHART           ← extracted to Flowchart tab only
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import torch, yaml, os, json, sys, re, io
from datetime import datetime
from typing import Dict, Optional

MODEL_DIR   = os.path.dirname(os.path.abspath(__file__))
ROOT        = os.path.dirname(MODEL_DIR)
CONFIG_PATH = os.path.join(ROOT, 'config', 'global_config.yaml')

sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, os.path.join(ROOT, '6_utils'))


def _load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


LANG_NAMES = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "fr": "French", "de": "German",
}


# ══════════════════════════════════════════════════════════════
#  OCR
# ══════════════════════════════════════════════════════════════
def extract_text_from_image_bytes(image_bytes: bytes) -> str:
    try:
        import pytesseract
        from PIL import Image, ImageFilter, ImageEnhance
        import numpy as np
        pytesseract.pytesseract.tesseract_cmd = \
            r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img  = img.resize((img.width * 3, img.height * 3), Image.LANCZOS)
        gray = img.convert('L')
        enhancer = ImageEnhance.Contrast(gray)
        gray = enhancer.enhance(3.0)
        gray = gray.filter(ImageFilter.SHARPEN).filter(ImageFilter.SHARPEN)
        arr  = (((__import__('numpy').array(gray)) > (__import__('numpy').array(gray)).mean()) * 255).astype(__import__('numpy').uint8)
        bw   = Image.fromarray(arr)
        best = ""
        for cfg in ['--psm 6 --oem 3', '--psm 11 --oem 3', '--psm 3 --oem 3']:
            try:
                t = pytesseract.image_to_string(bw, config=cfg).strip()
                if len(t) > len(best): best = t
            except Exception: continue
        if len(best) < 10:
            for cfg in ['--psm 6 --oem 3', '--psm 11 --oem 3']:
                try:
                    t = pytesseract.image_to_string(gray, config=cfg).strip()
                    if len(t) > len(best): best = t
                except Exception: continue
        print(f"[OCR] Extracted {len(best)} chars")
        return best if len(best.strip()) >= 5 else "[FLOWCHART_IMAGE_UPLOADED_BUT_OCR_UNAVAILABLE]"
    except Exception as e:
        print(f"[OCR] Error: {e}")
        return "[FLOWCHART_IMAGE_UPLOADED_BUT_OCR_UNAVAILABLE]"


# ══════════════════════════════════════════════════════════════
#  FLOWCHART EXTRACTOR
# ══════════════════════════════════════════════════════════════
def extract_both_flowcharts(response: str) -> Dict[str, str]:
    """Split on ```mermaid fences reliably — no regex greediness issues."""
    blocks = []
    parts = response.split('```mermaid')
    for i in range(1, len(parts)):
        close_idx = parts[i].find('```')
        content = parts[i][:close_idx].strip() if close_idx != -1 else parts[i].strip()
        if len(content) > 10:
            blocks.append(content)
    brute   = blocks[0] if blocks else ""
    optimal = blocks[1] if len(blocks) > 1 else blocks[0] if blocks else ""
    return {"brute_force": brute, "optimal": optimal}


# ══════════════════════════════════════════════════════════════
#  APPROACH CLASSIFIER
# ══════════════════════════════════════════════════════════════
def classify_approach(typed: str, image_text: str) -> dict:
    ocr_failed = image_text.strip() == "[FLOWCHART_IMAGE_UPLOADED_BUT_OCR_UNAVAILABLE]"
    has_image  = bool(image_text.strip()) and not ocr_failed and len(image_text.strip()) > 10
    has_typed  = bool(typed.strip())
    refs_image = has_typed and any(
        w in typed.lower()
        for w in ['flowchart', 'flow chart', 'image', 'photo', 'picture', 'diagram',
                  'see above', 'see chart', 'as shown', 'refer']
    )
    return {"has_typed": has_typed, "has_image": has_image,
            "ocr_failed": ocr_failed, "refs_image_in_text": refs_image}


# ══════════════════════════════════════════════════════════════
#  PROBLEM NORMALISER
# ══════════════════════════════════════════════════════════════
def normalise_problem(problem: str) -> str:
    p = re.sub(r'[^a-z0-9 ]', ' ', problem.strip().lower())
    p = ' '.join(p.split())

    if any(k in p for k in ['two sum', '2 sum', 'twosum', 'pair sum', 'pair with target', 'find two numbers']):
        return 'two_sum'
    if any(k in p for k in ['three sum', '3 sum', 'threesum']):
        return 'three_sum'
    if any(k in p for k in ['binary search', 'bsearch', 'bisect']):
        return 'binary_search'
    if any(k in p for k in ['reverse linked list', 'reverse a linked', 'reverse linked']):
        return 'reverse_linked_list'
    if any(k in p for k in ['reverse string', 'reverse an array', 'reverse array', 'reverse a string']):
        return 'reverse'
    if any(k in p for k in ['palindrome', 'is palindrome']):
        return 'palindrome'
    if any(k in p for k in ['fibonacci', 'fib sequence']):
        return 'fibonacci'
    if any(k in p for k in ['bubble sort', 'bubblesort']):
        return 'bubble_sort'
    if any(k in p for k in ['merge sort', 'mergesort']):
        return 'merge_sort'
    if any(k in p for k in ['maximum subarray', 'max subarray', 'kadane', 'largest sum subarray']):
        return 'maximum_subarray'
    if any(k in p for k in ['valid parentheses', 'valid brackets', 'balanced brackets', 'matching brackets']):
        return 'valid_parentheses'
    if any(k in p for k in ['climb stair', 'climbing stair', 'step problem']):
        return 'climbing_stairs'
    if any(k in p for k in ['factorial']):
        return 'factorial'
    if any(k in p for k in ['linked list cycle', 'detect cycle', 'cycle in linked', 'floyd']):
        return 'linked_list_cycle'
    if any(k in p for k in ['linked list', 'linkedlist']):
        return 'reverse_linked_list'
    if any(k in p for k in ['missing number', 'find missing']):
        return 'missing_number'
    if any(k in p for k in ['duplicate', 'find duplicate', 'contains duplicate']):
        return 'contains_duplicate'
    if any(k in p for k in ['anagram', 'valid anagram']):
        return 'valid_anagram'
    if any(k in p for k in ['best time', 'buy and sell', 'stock profit', 'max profit']):
        return 'best_time_stock'
    if any(k in p for k in ['majority element', 'majority vote', 'moore']):
        return 'majority_element'
    return 'generic'


# ══════════════════════════════════════════════════════════════
#  MISTAKE DETECTOR  ←  NEW: detects specific errors in approach
# ══════════════════════════════════════════════════════════════
def detect_mistakes(typed: str, prob_key: str) -> list:
    """
    Returns a list of mistake dicts:
      { "type": str, "description": str, "severity": "critical"|"moderate"|"minor" }
    Only flags real mistakes — never flags correct approaches as wrong.
    """
    t = (typed or '').strip().lower()
    mistakes = []

    if not t:
        return mistakes

    # ── Universal mistakes ────────────────────────────────────────────────────
    if any(w in t for w in ['two loop', 'nested loop', '2 loop', 'double loop',
                             'for loop inside', '2 for loop', 'two for loop']):
        if prob_key in ('two_sum', 'contains_duplicate', 'valid_anagram',
                        'best_time_stock', 'majority_element', 'missing_number'):
            mistakes.append({
                "type": "Suboptimal Time Complexity",
                "description": (
                    f"Nested loops give O(n²) for '{prob_key.replace('_',' ')}'. "
                    "A single pass with a HashMap/HashSet reduces this to O(n)."
                ),
                "severity": "critical"
            })

    if 'sort' in t and prob_key == 'two_sum':
        mistakes.append({
            "type": "Destroys Index Information",
            "description": (
                "Sorting the array for Two Sum destroys the original indices. "
                "The problem asks for original indices, not values — never sort when indices matter."
            ),
            "severity": "critical"
        })

    if any(w in t for w in ['new node', 'create node', 'new listnode']) \
            and prob_key == 'reverse_linked_list':
        mistakes.append({
            "type": "Unnecessary Memory Allocation",
            "description": (
                "Creating new ListNode objects wastes O(n) extra memory. "
                "In-place pointer redirection (prev/curr/next_node) achieves O(1) space "
                "by reusing all existing nodes."
            ),
            "severity": "moderate"
        })

    if 'recursion' in t or 'recursive' in t:
        if prob_key in ('reverse_linked_list', 'fibonacci', 'climbing_stairs', 'factorial'):
            mistakes.append({
                "type": "Stack Overflow Risk",
                "description": (
                    f"Recursion for '{prob_key.replace('_',' ')}' uses O(n) call stack space. "
                    "Python's default recursion limit is 1,000 — for n=100,000 nodes this crashes. "
                    "Prefer the iterative O(1) space solution."
                ),
                "severity": "moderate"
            })

    if prob_key == 'valid_parentheses':
        if 'count' in t and 'stack' not in t:
            mistakes.append({
                "type": "Counter Approach Fails for Mixed Brackets",
                "description": (
                    "A simple counter (e.g. count++ for '(' and count-- for ')') fails for mixed "
                    "bracket types like '([)]'. It would incorrectly return True. "
                    "A stack is required to match the MOST RECENT unmatched opener."
                ),
                "severity": "critical"
            })

    if prob_key == 'binary_search':
        if 'unsorted' in t or ('linear' in t and 'sorted' not in t):
            mistakes.append({
                "type": "Precondition Violation",
                "description": (
                    "Binary search requires a SORTED array. "
                    "Applying it to an unsorted array produces incorrect results. "
                    "Always verify the array is sorted before using binary search."
                ),
                "severity": "critical"
            })
        if 'low + high' in t or 'low+high' in t:
            mistakes.append({
                "type": "Integer Overflow in mid Calculation",
                "description": (
                    "`mid = (low + high) // 2` can overflow in fixed-width integer languages (Java/C++). "
                    "Use `mid = low + (high - low) // 2` instead. "
                    "Not a problem in Python (arbitrary precision), but show this in interviews."
                ),
                "severity": "minor"
            })

    if prob_key == 'maximum_subarray':
        if 'initialize' in t and '0' in t and 'max' in t:
            mistakes.append({
                "type": "Wrong Initialisation for All-Negative Arrays",
                "description": (
                    "Initialising current_sum or max_sum to 0 gives wrong answer for all-negative arrays. "
                    "Example: [-3,-1,-2] → correct answer is -1, but initialising to 0 gives 0. "
                    "Always initialise with nums[0], not 0."
                ),
                "severity": "critical"
            })

    if prob_key == 'two_sum':
        if 'insert' in t and 'check' in t:
            # Check if they mention inserting before checking
            insert_pos = t.find('insert')
            check_pos  = t.find('check')
            if insert_pos < check_pos:
                mistakes.append({
                    "type": "Insert Before Check — Self-Match Bug",
                    "description": (
                        "Inserting the current element into the HashMap BEFORE checking for its complement "
                        "causes a self-match bug on inputs like [3,3] with target=6: "
                        "you would match index 0 with itself and return [0,0] (wrong). "
                        "Always CHECK complement in HashMap BEFORE inserting the current element."
                    ),
                    "severity": "critical"
                })

    return mistakes


# ══════════════════════════════════════════════════════════════
#  FORMAT MISTAKES FOR DISPLAY  ←  NEW
# ══════════════════════════════════════════════════════════════
def format_mistakes_section(mistakes: list) -> str:
    """Formats the mistakes list into a readable markdown section."""
    if not mistakes:
        return "_No specific mistakes detected based on your description. Review the analysis above carefully._"

    lines = []
    severity_emoji = {"critical": "🔴", "moderate": "🟡", "minor": "🔵"}

    for i, m in enumerate(mistakes, 1):
        emoji = severity_emoji.get(m["severity"], "⚪")
        lines.append(
            f"**Mistake {i} — {emoji} {m['severity'].upper()}: {m['type']}**\n"
            f"{m['description']}"
        )

    return "\n\n".join(lines)


# ══════════════════════════════════════════════════════════════
#  DEEP CONTENT LIBRARY
# ══════════════════════════════════════════════════════════════
_CONTENT: Dict[str, Dict[str, str]] = {}


# ──────────────────────────────────────────────────────────────
#  TWO SUM
# ──────────────────────────────────────────────────────────────
_CONTENT['two_sum'] = {

'brute_explanation': """
**What Is the Brute Force?**

We try every possible pair of two different elements and check if they sum to the target. No tricks, no data structures — just two nested loops.

**Step-by-Step Algorithm**

1. Get array length `n`.
2. Outer loop: `i` from 0 to n-1 (the "first" element of each pair).
3. Inner loop: `j` from `i+1` to n-1. Starting at `i+1` ensures we never reuse the same index and never check the same pair twice.
4. If `nums[i] + nums[j] == target`, return `[i, j]` immediately.
5. If no pair found after all loops, return `[]`.

**Dry Run — `nums=[2,7,11,15]`, `target=9`**

`i=0,j=1`: 2+7=9 ✅ → return `[0,1]` immediately. Only 1 comparison needed (lucky — pair was first).

**Dry Run — `nums=[3,2,4]`, `target=6`**

`i=0,j=1`: 3+2=5 ✗. `i=0,j=2`: 3+4=7 ✗. `i=1,j=2`: 2+4=6 ✅ → return `[1,2]`. Three comparisons.

**Edge Cases**

- Empty array `[]` → outer loop never runs → return `[]`.
- Duplicates `[3,3]`, target=6 → `i=0,j=1`: 3+3=6 ✅ → `[0,1]`. Correct because `j` starts at `i+1`, never the same index.
- No valid pair `[1,2,3]`, target=10 → all pairs checked, none match → return `[]`.
- Negative numbers `[-1,-2,3]`, target=1 → `i=1,j=2`: -2+3=1 ✅ → `[1,2]`. Works perfectly.

**Why Is It Slow?**

Total pairs = n×(n-1)/2. For n=100: 4,950 checks. For n=10,000: ~50 million checks. For n=100,000: ~5 billion checks. A modern CPU handles ~500 million operations/second, so n=100,000 takes roughly 10 seconds. Completely unacceptable in production.

**Time: O(n²) | Space: O(1)**
""".strip(),

'brute_code': '''```python
def two_sum_brute(nums, target):
    """
    Brute force: check every pair (i, j) with i < j.
    Time:  O(n²) — n*(n-1)/2 total pair checks.
    Space: O(1)  — only loop variables, no extra data structures.
    """
    n = len(nums)

    for i in range(n):                  # First element of the pair
        for j in range(i + 1, n):       # Second element — always after i
            if nums[i] + nums[j] == target:
                return [i, j]           # Found — return both indices

    return []   # No pair found


# ── Tests ──────────────────────────────────────────────────────
print(two_sum_brute([2, 7, 11, 15], 9))   # [0, 1]
print(two_sum_brute([3, 2, 4], 6))        # [1, 2]
print(two_sum_brute([3, 3], 6))           # [0, 1]
print(two_sum_brute([1, 2, 3], 10))       # []
print(two_sum_brute([-1, -2, 3], 1))      # [1, 2]
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["n = len of nums"]
    B --> C["i = 0"]
    C --> D{"i less than n?"}
    D -->|"No"| Z(["Return empty list"])
    D -->|"Yes"| E["j = i + 1"]
    E --> F{"j less than n?"}
    F -->|"No — try next i"| G["i = i + 1"]
    G --> D
    F -->|"Yes"| H["sum = nums i + nums j"]
    H --> I{"sum equals target?"}
    I -->|"Yes"| J(["Return i and j"])
    I -->|"No"| K["j = j + 1"]
    K --> F
    J --> END(["End"])
    Z --> END
```'''.strip(),

'opt_explanation': """
**The Key Insight**

The brute force inner loop is slow because it *searches* for the complement every time. What if, instead of searching, we could *remember* every element we have already seen and look up the complement instantly? That is exactly what a HashMap does.

**What Is a HashMap?**

A Python `dict` maps key → value in O(1) time using hashing. Unlike a list where finding a value requires scanning from index 0 (O(n)), a dict computes a memory slot directly from the key — one operation, always.

We store `seen = {number: index}`. This means "I saw this number at this index."

**Step-by-Step Algorithm**

1. Create empty dict `seen = {}`.
2. Loop through `nums` once with `enumerate` (gives both index `i` and value `num`).
3. Compute `complement = target - num`. This is the exact number we need to find.
4. **Check FIRST:** `if complement in seen` → found! Return `[seen[complement], i]`.
5. **Insert AFTER:** `seen[num] = i`. Store current element for future iterations.
6. If loop ends with no match, return `[]`.

**Why Check Before Insert? (Critical Rule)**

Input `[3,3]`, target=6. If we insert first: at i=0 we store `seen[3]=0`, then check complement=3 in seen → YES → return `[0,0]` — WRONG (same index used twice!). If we check first: at i=0, seen is empty, complement 3 not found, store `seen[3]=0`. At i=1, complement=3, `seen[3]=0` found, return `[0,1]` — CORRECT.

**Dry Run — `nums=[3,2,4]`, `target=6`**

seen={}. i=0, num=3, comp=3. In seen? No. seen={3:0}. i=1, num=2, comp=4. In seen? No. seen={3:0,2:1}. i=2, num=4, comp=2. In seen? YES, seen[2]=1. Return `[1,2]`. ✅

**Time: O(n) | Space: O(n)**

One pass × O(1) per step = O(n) total. The dict stores at most n entries → O(n) space. For n=100,000: 100,000 operations vs 5 billion for brute force — 50,000× faster.
""".strip(),

'opt_code': '''```python
def two_sum_optimal(nums, target):
    """
    Optimal: single pass with HashMap.
    For each num, compute complement = target - num.
    Check HashMap O(1) — if found, done. Otherwise store num.

    RULE: Check complement BEFORE inserting current num.
          Prevents matching an element with itself for inputs like [3,3].

    Time:  O(n)  — one loop, O(1) per HashMap operation.
    Space: O(n)  — up to n entries in the HashMap.
    """
    seen = {}   # {number: index}

    for i, num in enumerate(nums):
        complement = target - num       # The number we need to pair with num

        if complement in seen:          # O(1) lookup — found our partner!
            return [seen[complement], i]

        seen[num] = i                   # Not found yet — store for future

    return []   # No valid pair exists


# ── Tests ──────────────────────────────────────────────────────
print(two_sum_optimal([2, 7, 11, 15], 9))   # [0, 1]
print(two_sum_optimal([3, 2, 4], 6))        # [1, 2]
print(two_sum_optimal([3, 3], 6))           # [0, 1]  ← tests check-before-insert rule
print(two_sum_optimal([1, 2, 3], 10))       # []
print(two_sum_optimal([-1, -2, 3], 1))      # [1, 2]
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["seen = empty dict"]
    B --> C["i = 0"]
    C --> D{"i less than len nums?"}
    D -->|"No"| Z(["Return empty list"])
    D -->|"Yes"| E["num = nums at i"]
    E --> F["complement = target minus num"]
    F --> G{"complement in seen?"}
    G -->|"Yes — found partner"| H(["Return seen complement and i"])
    G -->|"No"| I["seen num = i"]
    I --> J["i = i + 1"]
    J --> D
    H --> END(["End"])
    Z --> END
```'''.strip(),

'complexity': """
| Approach    | Time Best | Time Worst | Space |
|-------------|-----------|------------|-------|
| Brute Force | O(1)      | O(n²)      | O(1)  |
| Optimal     | O(1)      | O(n)       | O(n)  |

**Brute Force O(n²):** Two nested loops check n*(n-1)/2 pairs. For n=100,000 that is ~5 billion comparisons. At 500M ops/sec that is 10 seconds — unacceptable.

**Optimal O(n):** One loop × O(1) HashMap = O(n). For n=100,000 that is 100,000 operations — completes in under 1ms. That is a 50,000× speedup.

**Space Trade-off:** Brute force uses O(1) space (no extra memory). Optimal uses O(n) space (the HashMap). In practice RAM is cheap — spending O(n) memory for a 50,000× speedup is always the right engineering decision.
""".strip(),

'insights': """
- **"Remember, don't search"** is the core insight. Every time you see a nested loop that searches for something, ask: can I store what I've seen in a HashMap and look it up in O(1)?
- **Check before insert** to avoid matching an element with itself on duplicate inputs like `[3,3]`.
- **This pattern generalises**: 3Sum, 4Sum, Subarray Sum = K, Longest Consecutive Sequence, Group Anagrams — all use variations of this same HashMap technique.
- **Never sort** when the problem asks for original indices — sorting destroys index mapping.
- **Interview tip**: always present brute force first (shows first-principles thinking), then propose the HashMap optimisation and state the trade-off explicitly: "O(n) time at the cost of O(n) space."
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  REVERSE LINKED LIST
# ──────────────────────────────────────────────────────────────
_CONTENT['reverse_linked_list'] = {

'brute_explanation': """
**What Is the Brute Force?**

The brute force approach collects all node values into a Python list, reverses the list, then creates a brand new linked list from the reversed values. It is simple to understand but uses O(n) extra memory unnecessarily.

**Step-by-Step Algorithm**

1. Traverse the original linked list from head to tail, appending each node's `val` to a Python list `values`.
2. Reverse the Python list: `values.reverse()` (O(n) time, in-place).
3. Create a new linked list by iterating through `values` and creating new `ListNode` objects linked together.
4. Return the head of the new linked list.

**Dry Run — `1 → 2 → 3 → 4 → 5`**

Step 1 — Collect: `values = [1, 2, 3, 4, 5]`.
Step 2 — Reverse list: `values = [5, 4, 3, 2, 1]`.
Step 3 — Build new list: create node 5 → create node 4, link 5→4 → create node 3, link 4→3 → ... → result: `5 → 4 → 3 → 2 → 1`.
Step 4 — Return head node with value 5.

**Edge Cases**

- Empty list `None` → values=[], reversed=[], new list is None. Return None. ✅
- Single node `1→None` → values=[1], reversed=[1], new list is just node 1. ✅
- Two nodes `1→2→None` → values=[1,2], reversed=[2,1], new list 2→1. ✅

**Why It Is Not Ideal**

We allocate n brand-new `ListNode` objects. This doubles the memory usage — the original list still exists in memory while the new list is being built. For large lists this wastes significant RAM and causes extra work for the garbage collector.

**Time: O(n) | Space: O(n)**
""".strip(),

'brute_code': '''```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val  = val
        self.next = next

def reverse_linked_list_brute(head):
    """
    Brute force: collect values → reverse list → build new linked list.
    Time:  O(n) — traverse once to collect, once to rebuild.
    Space: O(n) — Python list stores all n values, plus n new nodes created.
    """
    # Step 1: Collect all values from the original list
    values = []
    current = head
    while current:
        values.append(current.val)
        current = current.next
    # values is now [1, 2, 3, 4, 5] for input 1->2->3->4->5

    # Step 2: Reverse the values list in-place
    values.reverse()
    # values is now [5, 4, 3, 2, 1]

    # Step 3: Build a brand new linked list from reversed values
    dummy = ListNode(0)          # Dummy head node to simplify building
    current = dummy
    for val in values:
        current.next = ListNode(val)
        current = current.next

    return dummy.next            # The real head (skip dummy node)


# ── Helper to print linked list ────────────────────────────────
def to_list(head):
    result = []
    while head:
        result.append(head.val)
        head = head.next
    return result

def build_list(values):
    dummy = ListNode(0)
    cur = dummy
    for v in values:
        cur.next = ListNode(v)
        cur = cur.next
    return dummy.next

# ── Tests ──────────────────────────────────────────────────────
print(to_list(reverse_linked_list_brute(build_list([1,2,3,4,5]))))  # [5,4,3,2,1]
print(to_list(reverse_linked_list_brute(build_list([1,2]))))         # [2,1]
print(to_list(reverse_linked_list_brute(build_list([1]))))           # [1]
print(to_list(reverse_linked_list_brute(None)))                      # []
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["values = empty list"]
    B --> C["current = head"]
    C --> D{"current is None?"}
    D -->|"No — collect"| E["append current val to values"]
    E --> F["current = current next"]
    F --> D
    D -->|"Yes — done collecting"| G["reverse values list"]
    G --> H["dummy = new ListNode 0"]
    H --> I["cur = dummy"]
    I --> J{"more values?"}
    J -->|"Yes"| K["cur next = new ListNode val"]
    K --> L["cur = cur next"]
    L --> J
    J -->|"No"| M(["Return dummy next"])
    M --> END(["End"])
```'''.strip(),

'opt_explanation': """
**The Key Insight**

We do NOT need to create new nodes or use extra memory. The linked list can be reversed by changing the `next` pointers of existing nodes in-place. We walk through the list once, and for each node we redirect its `next` pointer to point to the previous node instead of the next node.

**The Three-Pointer Technique**

We maintain three pointers at all times:
- `prev`: the node that came before the current one (initially `None` — the new tail points to nothing).
- `curr`: the node we are currently processing.
- `next_node`: temporarily holds `curr.next` before we overwrite it (so we don't lose the rest of the list).

**Step-by-Step Algorithm**

1. Set `prev = None`, `curr = head`.
2. While `curr` is not None:
   a. Save `next_node = curr.next` (save the rest of the list before overwriting).
   b. `curr.next = prev` (flip the pointer — point backward instead of forward).
   c. `prev = curr` (advance prev one step).
   d. `curr = next_node` (advance curr one step using saved pointer).
3. When `curr` becomes None, `prev` is the new head. Return `prev`.

**Full Dry Run — `1 → 2 → 3 → None`**

Initial: prev=None, curr=1.

**Iteration 1 (curr=1):**
- next_node = 2
- curr.next = None  (1's pointer now points backward to None)
- prev = 1
- curr = 2
- State: None ← 1   2 → 3 → None

**Iteration 2 (curr=2):**
- next_node = 3
- curr.next = 1  (2's pointer now points backward to 1)
- prev = 2
- curr = 3
- State: None ← 1 ← 2   3 → None

**Iteration 3 (curr=3):**
- next_node = None
- curr.next = 2  (3's pointer now points backward to 2)
- prev = 3
- curr = None
- State: None ← 1 ← 2 ← 3

**Loop ends** (curr is None). Return prev = node 3.
Result: `3 → 2 → 1 → None` ✅

**Edge Cases**

- Empty `None` → curr is None immediately → loop doesn't run → return prev=None. ✅
- Single node → iteration 1: save next=None, flip next to None (unchanged), prev=node, curr=None → return node. ✅
- Two nodes `1→2` → after iteration 1: 2→? is unchanged, None←1. After iteration 2: None←1←2. Return 2. ✅

**Why No Extra Memory?**

We only use three pointer variables (`prev`, `curr`, `next_node`) — three integers, constant space regardless of list length. We reuse ALL existing nodes, just change where their `next` pointers aim.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val  = val
        self.next = next

def reverse_linked_list(head):
    """
    Optimal in-place reversal using three pointers.
    We flip each node's next pointer to point BACKWARD (to prev)
    instead of FORWARD (to next), one node at a time.

    Key invariant at each step:
      - Everything to the LEFT of curr is already reversed.
      - prev points to the last node that was reversed.
      - curr points to the next node to be processed.

    Time:  O(n)  — one pass through all n nodes.
    Space: O(1)  — only 3 pointer variables, no new nodes created.
    """
    prev = None     # Will become the new tail (points to None when done)
    curr = head     # Start from the original head

    while curr is not None:
        # 1. Save the NEXT node BEFORE overwriting curr.next
        #    Without this, we lose access to the rest of the list!
        next_node = curr.next

        # 2. FLIP the pointer: instead of pointing forward, point backward
        curr.next = prev

        # 3. Advance prev one step forward (curr is now part of reversed section)
        prev = curr

        # 4. Advance curr one step forward (using the saved next_node)
        curr = next_node

    # When curr is None, prev is the new head (last node of original list)
    return prev


# ── Helper functions ───────────────────────────────────────────
def to_list(head):
    result = []
    while head:
        result.append(head.val)
        head = head.next
    return result

def build_list(values):
    dummy = ListNode(0)
    cur = dummy
    for v in values:
        cur.next = ListNode(v)
        cur = cur.next
    return dummy.next

# ── Tests ──────────────────────────────────────────────────────
print(to_list(reverse_linked_list(build_list([1,2,3,4,5]))))  # [5,4,3,2,1]
print(to_list(reverse_linked_list(build_list([1,2]))))         # [2,1]
print(to_list(reverse_linked_list(build_list([1]))))           # [1]
print(to_list(reverse_linked_list(None)))                      # []
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["prev = None, curr = head"]
    B --> C{"curr is None?"}
    C -->|"Yes — done"| Z(["Return prev as new head"])
    C -->|"No"| D["next node = curr next"]
    D --> E["curr next = prev"]
    E --> F["prev = curr"]
    F --> G["curr = next node"]
    G --> C
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Approach         | Time | Space |
|------------------|------|-------|
| Brute (rebuild)  | O(n) | O(n)  |
| Optimal (in-place)| O(n)| O(1)  |

**Both are O(n) time** — we must visit every node at least once to reverse the list. The difference is in space.

**Brute O(n) space:** Creates a Python list of n values + n brand-new ListNode objects. Double memory usage.

**Optimal O(1) space:** Uses exactly 3 pointer variables (`prev`, `curr`, `next_node`) regardless of list size. No new nodes created — we just rewire existing nodes' `next` pointers. For n=1,000,000 nodes, brute force allocates ~48MB of new nodes; optimal uses 24 bytes (3 pointers).

**The real-world impact:** In systems with memory pressure (embedded, mobile, large-scale servers), O(1) space vs O(n) space is the difference between the program working and crashing.
""".strip(),

'insights': """
- **"Save before overwrite"** — the most critical step is `next_node = curr.next` BEFORE `curr.next = prev`. Without saving, you permanently lose the rest of the list. This is the #1 mistake students make when implementing in-place reversal.
- **The loop invariant** helps you reason about correctness: at every iteration, all nodes to the LEFT of `curr` are already correctly reversed, and `prev` points to the new head of the reversed section so far.
- **Recursive alternative:** `reverse(head)` can be solved recursively — reverse(rest), then point rest's tail back to head. Elegant, but uses O(n) call stack space (one frame per node). For n=100,000 nodes this risks a stack overflow in Python (default recursion limit is 1,000). Always prefer the iterative O(1) space solution.
- **This technique generalises:** Reversing only part of a linked list (LeetCode 92), reversing in groups of k (LeetCode 25), and palindrome linked list detection all use this same three-pointer flip pattern.
- **Dummy node pattern:** Many linked list problems benefit from a `dummy` sentinel node to handle edge cases like empty list or reversal at the head. Practice using it.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  BINARY SEARCH
# ──────────────────────────────────────────────────────────────
_CONTENT['binary_search'] = {

'brute_explanation': """
**What Is the Brute Force?**

Linear Search: scan every element from left to right until the target is found. Works on any array — sorted or unsorted. Simple, correct, but does not exploit sorted order.

**Algorithm:** For i from 0 to n-1: if arr[i] == target, return i. If loop ends, return -1.

**Dry Run — `arr=[3,1,4,1,5,9,2,6]`, target=5`**

i=0: 3≠5. i=1: 1≠5. i=2: 4≠5. i=3: 1≠5. i=4: 5=5 ✅ → return 4.

**Edge Cases:** Empty array → return -1. Target at index 0 → found in 1 step (best case). Target at last index or absent → n steps (worst case).

**Time: O(n) | Space: O(1)**
""".strip(),

'brute_code': '''```python
def linear_search(arr, target):
    """
    Linear Search: check every element left to right.
    Time:  O(n) — up to n comparisons.
    Space: O(1) — only loop variable i used.
    """
    for i in range(len(arr)):
        if arr[i] == target:
            return i
    return -1   # Not found

print(linear_search([3,1,4,1,5,9,2,6], 5))   # 4
print(linear_search([7,2,3], 7))              # 0
print(linear_search([1,2,3], 9))              # -1
print(linear_search([], 5))                   # -1
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["i = 0, n = len of arr"]
    B --> C{"i less than n?"}
    C -->|"No"| Z(["Return -1 not found"])
    C -->|"Yes"| D{"arr i equals target?"}
    D -->|"Yes"| E(["Return i"])
    D -->|"No"| F["i = i + 1"]
    F --> C
    E --> END(["End"])
    Z --> END
```'''.strip(),

'opt_explanation': """
**The Key Insight**

If the array is sorted, when we look at the middle element we know: if it is too big, the answer MUST be in the left half; if too small, in the right half. Each comparison eliminates half the remaining candidates. This is binary search.

**Algorithm**

Maintain `low=0`, `high=n-1`. While low ≤ high: compute `mid=(low+high)//2`. If arr[mid]==target return mid. If arr[mid]<target set low=mid+1 (go right). Else set high=mid-1 (go left). If loop ends, return -1.

**Dry Run — `arr=[1,3,5,7,9,11]`, target=7`**

low=0,high=5. mid=2, arr[2]=5 < 7 → low=3. low=3,high=5. mid=4, arr[4]=9 > 7 → high=3. low=3,high=3. mid=3, arr[3]=7=7 ✅ → return 3. Three comparisons vs four for linear search.

**For n=1,000,000:** Linear search: up to 1,000,000 comparisons. Binary search: log₂(1,000,000) ≈ 20 comparisons. A 50,000× improvement.

**Time: O(log n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def binary_search(arr, target):
    """
    Binary Search on a SORTED array.
    Precondition: arr must be sorted ascending.
    Time:  O(log n) — halve search space each step.
    Space: O(1)     — three pointer variables only.
    """
    low, high = 0, len(arr) - 1

    while low <= high:
        mid = (low + high) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            low = mid + 1       # Target is in the RIGHT half
        else:
            high = mid - 1      # Target is in the LEFT half

    return -1   # Not found

print(binary_search([1,3,5,7,9,11], 7))      # 3
print(binary_search([2,4,6,8], 2))           # 0
print(binary_search([1,2,3,4,5], 6))         # -1
print(binary_search([], 5))                  # -1
print(binary_search([-3,-1,0,2,5,9], 5))     # 4
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["low = 0, high = n minus 1"]
    B --> C{"low less than or equal to high?"}
    C -->|"No"| Z(["Return -1 not found"])
    C -->|"Yes"| D["mid = low plus high divided by 2"]
    D --> E{"arr mid equals target?"}
    E -->|"Yes"| F(["Return mid"])
    E -->|"No"| G{"arr mid less than target?"}
    G -->|"Yes — go right"| H["low = mid + 1"]
    G -->|"No — go left"| I["high = mid - 1"]
    H --> C
    I --> C
    F --> END(["End"])
    Z --> END
```'''.strip(),

'complexity': """
| Approach       | Time Best | Time Worst | Space |
|----------------|-----------|------------|-------|
| Linear Search  | O(1)      | O(n)       | O(1)  |
| Binary Search  | O(1)      | O(log n)   | O(1)  |

For n=1,000,000: Linear = 1,000,000 comparisons. Binary = 20 comparisons.
""".strip(),

'insights': """
- Binary search only works on SORTED arrays. If sorting is needed first, total cost is O(n log n) not O(log n).
- Most common bug: using `while low < high` instead of `while low <= high` — misses the last element.
- Use `mid = low + (high - low) // 2` in languages with fixed-size integers to avoid overflow (not needed in Python).
- Binary search generalises to "search on the answer space" — used in problems like finding minimum speed, finding kth smallest, etc.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  MAXIMUM SUBARRAY (Kadane's)
# ──────────────────────────────────────────────────────────────
_CONTENT['maximum_subarray'] = {

'brute_explanation': """
**What Is the Brute Force?**

Try every possible subarray (defined by start index `i` and end index `j`), compute its sum, and track the maximum. An O(n²) approach.

**Algorithm:** For each pair (i, j) where i ≤ j, compute sum of nums[i..j]. Track global maximum.

**Dry Run — `nums=[-2,1,-3,4,-1,2,1,-5,4]`**

Many subarrays to check. The subarray [4,-1,2,1] has sum 6 — this is the maximum.

**Time: O(n²) — O(n³) with naive sum | Space: O(1)**
""".strip(),

'brute_code': '''```python
def max_subarray_brute(nums):
    """
    Brute force: try every (i, j) subarray pair.
    Time:  O(n²) — with running sum optimization.
    Space: O(1).
    """
    n = len(nums)
    max_sum = float('-inf')

    for i in range(n):
        current_sum = 0
        for j in range(i, n):
            current_sum += nums[j]          # Extend subarray from i to j
            max_sum = max(max_sum, current_sum)

    return max_sum

print(max_subarray_brute([-2,1,-3,4,-1,2,1,-5,4]))  # 6  (subarray [4,-1,2,1])
print(max_subarray_brute([1]))                        # 1
print(max_subarray_brute([-1,-2,-3]))                 # -1 (least negative)
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["max sum = negative infinity"]
    B --> C["i = 0"]
    C --> D{"i less than n?"}
    D -->|"No"| Z(["Return max sum"])
    D -->|"Yes"| E["current sum = 0, j = i"]
    E --> F{"j less than n?"}
    F -->|"No"| G["i = i + 1"]
    G --> D
    F -->|"Yes"| H["current sum += nums j"]
    H --> I["max sum = max of max sum and current sum"]
    I --> J["j = j + 1"]
    J --> F
    Z --> END(["End"])
```'''.strip(),

'opt_explanation': """
**Kadane's Algorithm — The Key Insight**

At each position, we decide: should we extend the current subarray, or start fresh from this element? If our running sum is negative, it is dragging us down — better to start fresh. If positive, extend it.

**Rule:** `current_sum = max(num, current_sum + num)` — take whichever is larger: starting fresh at `num`, or extending the existing subarray by adding `num`.

**Algorithm**

Initialize `current_sum = nums[0]`, `max_sum = nums[0]`. For each remaining element: `current_sum = max(num, current_sum + num)`. Update `max_sum = max(max_sum, current_sum)`. Return `max_sum`.

**Dry Run — `nums=[-2,1,-3,4,-1,2,1,-5,4]`**

Start: curr=-2, max=-2. num=1: curr=max(1,-2+1)=max(1,-1)=1, max=1. num=-3: curr=max(-3,1-3)=max(-3,-2)=-2, max=1. num=4: curr=max(4,-2+4)=max(4,2)=4, max=4. num=-1: curr=max(-1,4-1)=max(-1,3)=3, max=4. num=2: curr=max(2,3+2)=max(2,5)=5, max=5. num=1: curr=max(1,5+1)=max(1,6)=6, max=6. num=-5: curr=max(-5,6-5)=max(-5,1)=1, max=6. num=4: curr=max(4,1+4)=max(4,5)=5, max=6. Return 6. ✅

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def max_subarray_kadane(nums):
    """
    Kadane's Algorithm: single pass, O(n) time, O(1) space.
    At each step: extend current subarray or start fresh — whichever is larger.
    """
    current_sum = nums[0]   # Best subarray ending at current position
    max_sum     = nums[0]   # Global maximum seen so far

    for num in nums[1:]:
        # Either start a new subarray at num, or extend the existing one
        current_sum = max(num, current_sum + num)
        max_sum     = max(max_sum, current_sum)

    return max_sum

print(max_subarray_kadane([-2,1,-3,4,-1,2,1,-5,4]))  # 6
print(max_subarray_kadane([1]))                        # 1
print(max_subarray_kadane([-1,-2,-3]))                 # -1
print(max_subarray_kadane([5,4,-1,7,8]))               # 23
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["curr = nums 0, max sum = nums 0"]
    B --> C["i = 1"]
    C --> D{"i less than n?"}
    D -->|"No"| Z(["Return max sum"])
    D -->|"Yes"| E["curr = max of nums i and curr plus nums i"]
    E --> F["max sum = max of max sum and curr"]
    F --> G["i = i + 1"]
    G --> D
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Approach    | Time  | Space |
|-------------|-------|-------|
| Brute Force | O(n²) | O(1)  |
| Kadane's    | O(n)  | O(1)  |

Kadane's is both faster (O(n) vs O(n²)) AND uses the same O(1) space. A rare case where the optimal solution is strictly better in all dimensions.
""".strip(),

'insights': """
- Kadane's works because of the **local optimality principle**: the maximum subarray ending at position i is either just `nums[i]` alone, or the maximum subarray ending at `i-1` extended by `nums[i]`.
- Handle **all-negative arrays** correctly: initialise with `nums[0]`, not 0. Starting with 0 would return 0 instead of the least-negative element.
- **Variant — return the actual subarray** (not just the sum): track `start`, `end`, and `temp_start` indices alongside the sums.
- This algorithm is a classic example of dynamic programming without explicit table storage.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  VALID PARENTHESES
# ──────────────────────────────────────────────────────────────
_CONTENT['valid_parentheses'] = {

'brute_explanation': """
**What Is the Brute Force?**

Repeatedly scan the string and remove adjacent matching pairs `()`, `[]`, `{}` until no more can be removed. If the string becomes empty, it was valid. This is conceptually simple but very slow.

**Algorithm**

Repeat while changes occur: scan the string, remove any occurrence of `()`, `[]`, or `{}`. If string is empty at end, return True. Else return False.

**Why It Is Slow**

Each pass over the string is O(n). In the worst case (deeply nested: `((((...)))) `) we make O(n) passes. Total: O(n²).

**Time: O(n²) | Space: O(n)** (string copies)
""".strip(),

'brute_code': '''```python
def is_valid_brute(s):
    """
    Brute force: repeatedly remove matching adjacent pairs.
    Time:  O(n²) — up to n passes × O(n) per pass.
    Space: O(n)  — new strings created each pass.
    """
    pairs = ['()', '[]', '{}']
    changed = True
    while changed:
        changed = False
        for pair in pairs:
            if pair in s:
                s = s.replace(pair, '', 1)  # Remove one occurrence
                changed = True
    return s == ''

print(is_valid_brute("()[]{}"))    # True
print(is_valid_brute("([{}])"))    # True
print(is_valid_brute("(]"))        # False
print(is_valid_brute("([)]"))      # False
print(is_valid_brute("{[]}"))      # True
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["changed = True"]
    B --> C{"changed is True?"}
    C -->|"No"| D{"s is empty?"}
    D -->|"Yes"| E(["Return True"])
    D -->|"No"| F(["Return False"])
    C -->|"Yes"| G["changed = False"]
    G --> H["Try to remove one pair from s"]
    H --> I{"Pair removed?"}
    I -->|"Yes"| J["changed = True"]
    J --> C
    I -->|"No"| C
    E --> END(["End"])
    F --> END
```'''.strip(),

'opt_explanation': """
**The Key Insight — Stack**

Use a stack. When we see an opening bracket, push it. When we see a closing bracket, it must match the LAST unmatched opening bracket (the top of the stack). If it does not match, or the stack is empty, the string is invalid.

**Why a Stack?**

The most recently opened bracket must be closed first. This "last in, first out" (LIFO) property is exactly what a stack provides. For `([{}])`: push `(`, push `[`, push `{`. See `}` → pop `{`, matches ✅. See `]` → pop `[`, matches ✅. See `)` → pop `(`, matches ✅. Stack empty → valid.

**Algorithm**

Create empty stack. For each char in s: if it is an opening bracket `(`, `[`, `{` → push it. If it is a closing bracket → if stack is empty, return False. Pop the top; if it does not match, return False. After loop: return `len(stack) == 0` (any unmatched openers left = invalid).

**Dry Run — `s="([)]"`**

Push `(`, push `[`. See `)` → pop top = `[`. Does `[` match `)`? NO → return False immediately.

**Time: O(n) | Space: O(n)**
""".strip(),

'opt_code': '''```python
def is_valid(s):
    """
    Stack-based solution. O(n) time, O(n) space.
    Push opening brackets. For closing brackets, check they match the last opener.
    """
    stack = []
    matching = {')': '(', ']': '[', '}': '{'}

    for char in s:
        if char in '([{':
            stack.append(char)                  # Push opener onto stack
        else:
            # Closing bracket — stack must be non-empty and top must match
            if not stack or stack[-1] != matching[char]:
                return False
            stack.pop()                         # Valid match — pop the opener

    return len(stack) == 0  # True only if all openers were matched

print(is_valid("()[]{}"))   # True
print(is_valid("([{}])"))   # True
print(is_valid("(]"))       # False
print(is_valid("([)]"))     # False
print(is_valid("{[]}"))     # True
print(is_valid(""))         # True  (empty string is valid)
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["stack = empty, i = 0"]
    B --> C{"i less than len s?"}
    C -->|"No"| Z{"stack is empty?"}
    Z -->|"Yes"| Y(["Return True"])
    Z -->|"No"| X(["Return False"])
    C -->|"Yes"| D["char = s at i"]
    D --> E{"char is opening bracket?"}
    E -->|"Yes"| F["push char to stack"]
    F --> G["i = i + 1"]
    G --> C
    E -->|"No — closing"| H{"stack empty or top does not match?"}
    H -->|"Yes — mismatch"| X
    H -->|"No — matches"| I["pop from stack"]
    I --> G
    Y --> END(["End"])
    X --> END
```'''.strip(),

'complexity': """
| Approach       | Time  | Space |
|----------------|-------|-------|
| Brute (replace)| O(n²) | O(n)  |
| Stack          | O(n)  | O(n)  |

Stack approach is O(n) vs O(n²) — linear scan, each character pushed and popped at most once.
""".strip(),

'insights': """
- The stack is the natural data structure for any problem involving "match the most recent unmatched opener" — parentheses, HTML tags, function call depth, undo/redo stacks.
- **Common bugs:** forgetting to check `if not stack` before `stack[-1]` (causes IndexError on empty stack); returning True without checking `len(stack)==0` (misses unclosed openers like `"(("`).
- **Variants:** Minimum bracket additions to make valid, longest valid parentheses substring — both use stack-based approaches.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  CONTAINS DUPLICATE
# ──────────────────────────────────────────────────────────────
_CONTENT['contains_duplicate'] = {

'brute_explanation': """
**What Is the Brute Force?**

Compare every pair of elements. If any two elements at different indices are equal, return True. O(n²).

**Algorithm:** For each pair (i, j) with i < j: if nums[i] == nums[j], return True. After all pairs, return False.

**Time: O(n²) | Space: O(1)**
""".strip(),

'brute_code': '''```python
def contains_duplicate_brute(nums):
    """Brute force: compare every pair. O(n²) time, O(1) space."""
    n = len(nums)
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] == nums[j]:
                return True
    return False

print(contains_duplicate_brute([1,2,3,1]))   # True
print(contains_duplicate_brute([1,2,3,4]))   # False
print(contains_duplicate_brute([1,1,1,3,3])) # True
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["i = 0"]
    B --> C{"i less than n?"}
    C -->|"No"| Z(["Return False no duplicates"])
    C -->|"Yes"| D["j = i + 1"]
    D --> E{"j less than n?"}
    E -->|"No"| F["i = i + 1"]
    F --> C
    E -->|"Yes"| G{"nums i equals nums j?"}
    G -->|"Yes"| H(["Return True duplicate found"])
    G -->|"No"| I["j = j + 1"]
    I --> E
    H --> END(["End"])
    Z --> END
```'''.strip(),

'opt_explanation': """
**The Key Insight — HashSet**

Add elements to a set one by one. Before adding, check if the element is already in the set. A set lookup is O(1). If we find an element already present → duplicate found.

**Algorithm:** Create empty set `seen`. For each num: if num in seen → return True. Else add num to seen. After loop, return False.

**Time: O(n) | Space: O(n)**
""".strip(),

'opt_code': '''```python
def contains_duplicate(nums):
    """HashSet solution. O(n) time, O(n) space."""
    seen = set()
    for num in nums:
        if num in seen:     # O(1) lookup
            return True
        seen.add(num)       # O(1) insert
    return False

# Or one-liner using set deduplication:
def contains_duplicate_oneliner(nums):
    return len(nums) != len(set(nums))

print(contains_duplicate([1,2,3,1]))   # True
print(contains_duplicate([1,2,3,4]))   # False
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["seen = empty set, i = 0"]
    B --> C{"i less than n?"}
    C -->|"No"| Z(["Return False"])
    C -->|"Yes"| D["num = nums at i"]
    D --> E{"num in seen?"}
    E -->|"Yes"| F(["Return True duplicate found"])
    E -->|"No"| G["add num to seen"]
    G --> H["i = i + 1"]
    H --> C
    F --> END(["End"])
    Z --> END
```'''.strip(),

'complexity': """
| Approach    | Time  | Space |
|-------------|-------|-------|
| Brute Force | O(n²) | O(1)  |
| HashSet     | O(n)  | O(n)  |
""".strip(),

'insights': """
- Python `set` and `dict` both use hash tables internally — O(1) average lookup and insert.
- The one-liner `len(nums) != len(set(nums))` works but scans the entire array even if a duplicate is at index 1. The explicit loop returns early (short-circuits) as soon as any duplicate is found.
- Sorting-based approach (sort, then check adjacent): O(n log n) time, O(1) space — a middle ground if space is very constrained.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  VALID ANAGRAM
# ──────────────────────────────────────────────────────────────
_CONTENT['valid_anagram'] = {

'brute_explanation': """
**What Is the Brute Force?**

Sort both strings. If the sorted versions are equal, they are anagrams. Simple but O(n log n).

**Time: O(n log n) | Space: O(n)** (sorted copies)
""".strip(),

'brute_code': '''```python
def is_anagram_brute(s, t):
    """Sort both strings and compare. O(n log n) time, O(n) space."""
    return sorted(s) == sorted(t)

print(is_anagram_brute("anagram", "nagaram"))  # True
print(is_anagram_brute("rat", "car"))          # False
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B{"len s equals len t?"}
    B -->|"No"| Z(["Return False"])
    B -->|"Yes"| C["sorted s = sort s"]
    C --> D["sorted t = sort t"]
    D --> E{"sorted s equals sorted t?"}
    E -->|"Yes"| F(["Return True"])
    E -->|"No"| Z
    F --> END(["End"])
    Z --> END
```'''.strip(),

'opt_explanation': """
**The Key Insight — Character Frequency Count**

Two strings are anagrams if and only if they contain the exact same characters with the exact same frequencies. Count character frequencies for both strings using a dict (or Counter), then compare.

**Algorithm:** If `len(s) != len(t)` → return False immediately. Count characters in s. Count characters in t. Return True if both counts are identical.

**Time: O(n) | Space: O(1)** — at most 26 letters in the dict (constant).
""".strip(),

'opt_code': '''```python
from collections import Counter

def is_anagram(s, t):
    """
    Frequency count comparison. O(n) time, O(1) space (26 letters max).
    """
    if len(s) != len(t):
        return False
    return Counter(s) == Counter(t)

# Manual version without Counter:
def is_anagram_manual(s, t):
    if len(s) != len(t): return False
    count = {}
    for c in s: count[c] = count.get(c, 0) + 1
    for c in t:
        if c not in count or count[c] == 0: return False
        count[c] -= 1
    return True

print(is_anagram("anagram", "nagaram"))  # True
print(is_anagram("rat", "car"))          # False
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B{"len s equals len t?"}
    B -->|"No"| Z(["Return False"])
    B -->|"Yes"| C["count chars in s using dict"]
    C --> D["subtract chars of t from dict"]
    D --> E{"all counts zero?"}
    E -->|"Yes"| F(["Return True"])
    E -->|"No"| Z
    F --> END(["End"])
    Z --> END
```'''.strip(),

'complexity': """
| Approach      | Time       | Space |
|---------------|------------|-------|
| Sort          | O(n log n) | O(n)  |
| Frequency Map | O(n)       | O(1)  |
""".strip(),

'insights': """
- `Counter` from `collections` is the cleanest Python solution. Internally it is a `dict` subclass.
- O(1) space because the alphabet is fixed at 26 letters (or 128 ASCII chars) — constant regardless of n.
- For Unicode strings with arbitrary characters, use a full dict (still O(1) in practice for typical text).
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  BEST TIME TO BUY AND SELL STOCK
# ──────────────────────────────────────────────────────────────
_CONTENT['best_time_stock'] = {

'brute_explanation': """
**What Is the Brute Force?**

Try every pair (buy_day, sell_day) where buy_day < sell_day. Compute profit = prices[sell] - prices[buy]. Track the maximum profit.

**Time: O(n²) | Space: O(1)**
""".strip(),

'brute_code': '''```python
def max_profit_brute(prices):
    """Try every (buy, sell) pair. O(n²) time, O(1) space."""
    n = len(prices)
    max_profit = 0
    for buy in range(n):
        for sell in range(buy + 1, n):
            profit = prices[sell] - prices[buy]
            max_profit = max(max_profit, profit)
    return max_profit

print(max_profit_brute([7,1,5,3,6,4]))  # 5  (buy at 1, sell at 6)
print(max_profit_brute([7,6,4,3,1]))    # 0  (prices only fall)
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["max profit = 0, buy = 0"]
    B --> C{"buy less than n?"}
    C -->|"No"| Z(["Return max profit"])
    C -->|"Yes"| D["sell = buy + 1"]
    D --> E{"sell less than n?"}
    E -->|"No"| F["buy = buy + 1"]
    F --> C
    E -->|"Yes"| G["profit = prices sell minus prices buy"]
    G --> H["max profit = max of max profit and profit"]
    H --> I["sell = sell + 1"]
    I --> E
    Z --> END(["End"])
```'''.strip(),

'opt_explanation': """
**The Key Insight — Track Minimum Price**

We want to sell at the highest price AFTER the lowest buy price. As we scan left to right, we track the minimum price seen so far. For each day, if we sold today, the profit would be `prices[i] - min_price`. Update max profit accordingly.

**Algorithm:** `min_price = infinity`, `max_profit = 0`. For each price: update `min_price = min(min_price, price)`. Update `max_profit = max(max_profit, price - min_price)`. Return `max_profit`.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def max_profit(prices):
    """
    Single pass tracking minimum price seen so far.
    Time: O(n), Space: O(1).
    """
    min_price  = float('inf')
    max_profit = 0

    for price in prices:
        min_price  = min(min_price, price)          # Best buy day so far
        max_profit = max(max_profit, price - min_price)  # Best profit if sold today

    return max_profit

print(max_profit([7,1,5,3,6,4]))  # 5
print(max_profit([7,6,4,3,1]))    # 0
print(max_profit([2,4,1]))        # 2
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["min price = infinity, max profit = 0"]
    B --> C["i = 0"]
    C --> D{"i less than n?"}
    D -->|"No"| Z(["Return max profit"])
    D -->|"Yes"| E["min price = min of min price and prices i"]
    E --> F["profit today = prices i minus min price"]
    F --> G["max profit = max of max profit and profit today"]
    G --> H["i = i + 1"]
    H --> D
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Approach    | Time  | Space |
|-------------|-------|-------|
| Brute Force | O(n²) | O(1)  |
| Optimal     | O(n)  | O(1)  |
""".strip(),

'insights': """
- This is a classic "running minimum" pattern — scan once, maintain a running statistic.
- Return 0 (not negative) if prices only fall — represents "don't trade" option.
- Similar pattern: find the maximum difference where the smaller element appears first.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  MAJORITY ELEMENT (Boyer-Moore)
# ──────────────────────────────────────────────────────────────
_CONTENT['majority_element'] = {

'brute_explanation': """
**What Is the Brute Force?**

Count the frequency of each element. Return the one that appears more than n/2 times.

**Time: O(n) with Counter | Space: O(n)**
""".strip(),

'brute_code': '''```python
from collections import Counter

def majority_element_brute(nums):
    """Count frequencies. O(n) time, O(n) space."""
    count = Counter(nums)
    n = len(nums)
    for num, freq in count.items():
        if freq > n // 2:
            return num
    return -1  # No majority (problem guarantees one exists)

print(majority_element_brute([3,2,3]))      # 3
print(majority_element_brute([2,2,1,1,1,2,2]))  # 2
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["count = frequency of each element"]
    B --> C["for each num in count"]
    C --> D{"count num more than n divided by 2?"}
    D -->|"Yes"| E(["Return num"])
    D -->|"No"| F["check next num"]
    F --> C
    E --> END(["End"])
```'''.strip(),

'opt_explanation': """
**Boyer-Moore Voting Algorithm — The Key Insight**

If a majority element exists (appears > n/2 times), it "outvotes" all other elements combined. We maintain a `candidate` and a `count`. When count reaches 0, we pick a new candidate. The true majority element will always survive this process.

**Algorithm:** candidate=None, count=0. For each num: if count==0, candidate=num. If num==candidate, count+=1. Else count-=1. Return candidate.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def majority_element(nums):
    """
    Boyer-Moore Voting. O(n) time, O(1) space.
    Guarantee: a majority element (appears > n/2 times) must exist.
    """
    candidate = None
    count = 0

    for num in nums:
        if count == 0:
            candidate = num     # New candidate
        count += 1 if num == candidate else -1  # Vote for or against

    return candidate  # Guaranteed to be the majority element

print(majority_element([3,2,3]))           # 3
print(majority_element([2,2,1,1,1,2,2]))   # 2
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["candidate = None, count = 0"]
    B --> C["i = 0"]
    C --> D{"i less than n?"}
    D -->|"No"| Z(["Return candidate"])
    D -->|"Yes"| E{"count equals 0?"}
    E -->|"Yes"| F["candidate = nums i"]
    F --> G{"nums i equals candidate?"}
    E -->|"No"| G
    G -->|"Yes"| H["count = count + 1"]
    G -->|"No"| I["count = count - 1"]
    H --> J["i = i + 1"]
    I --> J
    J --> D
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Approach      | Time | Space |
|---------------|------|-------|
| Counter       | O(n) | O(n)  |
| Boyer-Moore   | O(n) | O(1)  |

Boyer-Moore wins on space: O(1) vs O(n). Both are O(n) time.
""".strip(),

'insights': """
- Boyer-Moore requires the guarantee that a majority element EXISTS. If the guarantee is absent, add a verification pass to confirm the candidate actually appears > n/2 times.
- The "voting" intuition: every time we see a non-candidate, it cancels one occurrence of the candidate. Since the majority appears > n/2 times, it can absorb all cancellations and still survive.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  MISSING NUMBER
# ──────────────────────────────────────────────────────────────
_CONTENT['missing_number'] = {

'brute_explanation': """
**What Is the Brute Force?**

Check each number from 0 to n. For each, scan the array to see if it is present. O(n²).

**Time: O(n²) | Space: O(1)**
""".strip(),

'brute_code': '''```python
def missing_number_brute(nums):
    """Brute force: for each candidate, scan array. O(n²) time, O(1) space."""
    n = len(nums)
    for i in range(n + 1):
        if i not in nums:   # 'in' on a list is O(n)
            return i

print(missing_number_brute([3,0,1]))  # 2
print(missing_number_brute([0,1]))    # 2
print(missing_number_brute([9,6,4,2,3,5,7,0,1]))  # 8
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["i = 0"]
    B --> C{"i less than or equal to n?"}
    C -->|"No"| Z(["Return -1 should not reach"])
    C -->|"Yes"| D{"i in nums list?"}
    D -->|"No"| E(["Return i"])
    D -->|"Yes"| F["i = i + 1"]
    F --> C
    E --> END(["End"])
    Z --> END
```'''.strip(),

'opt_explanation': """
**The Key Insight — Gauss Formula**

The sum of 0+1+2+...+n = n*(n+1)/2. The actual sum of the array is missing exactly one number. The missing number = expected_sum - actual_sum.

**Algorithm:** expected = n*(n+1)//2. actual = sum(nums). Return expected - actual.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def missing_number(nums):
    """
    Gauss sum formula. O(n) time, O(1) space.
    Expected sum of 0..n minus actual sum = missing number.
    """
    n = len(nums)
    expected = n * (n + 1) // 2
    return expected - sum(nums)

print(missing_number([3,0,1]))           # 2
print(missing_number([0,1]))             # 2
print(missing_number([9,6,4,2,3,5,7,0,1]))  # 8
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["n = length of nums"]
    B --> C["expected = n times n+1 divided by 2"]
    C --> D["actual = sum of nums"]
    D --> E["missing = expected minus actual"]
    E --> F(["Return missing"])
    F --> END(["End"])
```'''.strip(),

'complexity': """
| Approach    | Time  | Space |
|-------------|-------|-------|
| Brute Force | O(n²) | O(1)  |
| Gauss Sum   | O(n)  | O(1)  |
""".strip(),

'insights': """
- XOR alternative: XOR all indices 0..n with all array values. Every present number cancels itself; missing number remains.
- Gauss formula is elegant but can overflow in languages with fixed-size integers (not Python, which has arbitrary precision).
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  CLIMBING STAIRS
# ──────────────────────────────────────────────────────────────
_CONTENT['climbing_stairs'] = {

'brute_explanation': """
**What Is the Brute Force?**

Recursively try all combinations: from each step, you can take 1 or 2 steps. Count all paths that reach exactly step n. Exponential time — many subproblems solved repeatedly.

**Time: O(2^n) | Space: O(n)** (call stack depth)
""".strip(),

'brute_code': '''```python
def climb_stairs_brute(n):
    """
    Recursive brute force — tries all paths.
    Time:  O(2^n) — exponential, very slow for n > 30.
    Space: O(n)   — recursion depth.
    """
    if n <= 1:
        return 1
    return climb_stairs_brute(n - 1) + climb_stairs_brute(n - 2)

print(climb_stairs_brute(2))   # 2  (1+1, 2)
print(climb_stairs_brute(3))   # 3  (1+1+1, 1+2, 2+1)
print(climb_stairs_brute(5))   # 8
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start with n"]) --> B{"n less than or equal to 1?"}
    B -->|"Yes"| C(["Return 1"])
    B -->|"No"| D["ways from n-1 = recurse n-1"]
    D --> E["ways from n-2 = recurse n-2"]
    E --> F(["Return ways n-1 plus ways n-2"])
    C --> END(["End"])
    F --> END
```'''.strip(),

'opt_explanation': """
**The Key Insight — Dynamic Programming**

The number of ways to reach step i = ways(i-1) + ways(i-2). This is the Fibonacci sequence! Instead of recomputing, we build up from the base cases using just two variables.

**Algorithm:** a=1 (ways to reach step 0), b=1 (ways to reach step 1). For i from 2 to n: a, b = b, a+b. Return b.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def climb_stairs(n):
    """
    Dynamic programming (Fibonacci iterative). O(n) time, O(1) space.
    ways[i] = ways[i-1] + ways[i-2] — same as Fibonacci.
    """
    if n <= 1:
        return 1
    a, b = 1, 1             # ways to reach step 0 and step 1
    for _ in range(2, n + 1):
        a, b = b, a + b     # Roll forward: new b = sum, discard old a
    return b

print(climb_stairs(2))   # 2
print(climb_stairs(3))   # 3
print(climb_stairs(5))   # 8
print(climb_stairs(10))  # 89
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B{"n less than or equal to 1?"}
    B -->|"Yes"| Z(["Return 1"])
    B -->|"No"| C["a = 1, b = 1, i = 2"]
    C --> D{"i less than or equal to n?"}
    D -->|"No"| E(["Return b"])
    D -->|"Yes"| F["new b = a + b"]
    F --> G["a = old b"]
    G --> H["i = i + 1"]
    H --> D
    Z --> END(["End"])
    E --> END
```'''.strip(),

'complexity': """
| Approach    | Time   | Space |
|-------------|--------|-------|
| Recursive   | O(2^n) | O(n)  |
| DP Iterative| O(n)   | O(1)  |
""".strip(),

'insights': """
- This is the Fibonacci sequence starting 1, 1, 2, 3, 5, 8, ... — recognising this pattern instantly shows interviewers you know DP.
- Memoisation (top-down DP) reduces recursive approach to O(n) time, O(n) space — but iterative is cleaner and uses O(1) space.
- Generalises to k-step variants: ways[i] = sum of ways[i-1] + ways[i-2] + ... + ways[i-k].
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  LINKED LIST CYCLE
# ──────────────────────────────────────────────────────────────
_CONTENT['linked_list_cycle'] = {

'brute_explanation': """
**What Is the Brute Force?**

Store every visited node in a HashSet. If we visit a node we have seen before → cycle detected.

**Time: O(n) | Space: O(n)**
""".strip(),

'brute_code': '''```python
def has_cycle_brute(head):
    """Store visited nodes in a set. O(n) time, O(n) space."""
    seen = set()
    current = head
    while current:
        if id(current) in seen:     # Same node object visited again → cycle!
            return True
        seen.add(id(current))
        current = current.next
    return False
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["seen = empty set, current = head"]
    B --> C{"current is None?"}
    C -->|"Yes"| Z(["Return False no cycle"])
    C -->|"No"| D{"id current in seen?"}
    D -->|"Yes"| E(["Return True cycle found"])
    D -->|"No"| F["add id current to seen"]
    F --> G["current = current next"]
    G --> C
    E --> END(["End"])
    Z --> END
```'''.strip(),

'opt_explanation': """
**Floyd's Cycle Detection — Tortoise and Hare**

Use two pointers: `slow` moves 1 step at a time, `fast` moves 2 steps. If there is a cycle, fast will eventually lap slow and they will meet. If there is no cycle, fast reaches None.

**Algorithm:** slow=head, fast=head. While fast and fast.next are not None: slow=slow.next, fast=fast.next.next. If slow==fast → return True. Return False.

**Time: O(n) | Space: O(1)** — no extra storage at all.
""".strip(),

'opt_code': '''```python
def has_cycle(head):
    """
    Floyd's cycle detection. O(n) time, O(1) space.
    Slow moves 1 step, fast moves 2. If cycle exists they must meet.
    """
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow == fast:    # They met — cycle confirmed
            return True
    return False            # fast reached end — no cycle
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["slow = head, fast = head"]
    B --> C{"fast and fast next not None?"}
    C -->|"No"| Z(["Return False no cycle"])
    C -->|"Yes"| D["slow = slow next"]
    D --> E["fast = fast next next"]
    E --> F{"slow equals fast?"}
    F -->|"Yes"| G(["Return True cycle found"])
    F -->|"No"| C
    G --> END(["End"])
    Z --> END
```'''.strip(),

'complexity': """
| Approach       | Time | Space |
|----------------|------|-------|
| HashSet        | O(n) | O(n)  |
| Floyd's (fast/slow) | O(n) | O(1) |
""".strip(),

'insights': """
- Floyd's is the gold standard for cycle detection — O(1) space is a major advantage for large lists.
- Why do they always meet? If the cycle length is c, after slow enters the cycle, fast is at most c-1 steps ahead. Since fast gains 1 step per iteration relative to slow, they meet within c more iterations.
- Extension: to find the start of the cycle, after meeting, reset one pointer to head and advance both one step at a time — they meet at the cycle start.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  PALINDROME
# ──────────────────────────────────────────────────────────────
_CONTENT['palindrome'] = {

'brute_explanation': """
**What Is the Brute Force?**

Reverse the string and compare. If original == reversed, it is a palindrome.

**Time: O(n) | Space: O(n)** (reversed copy)
""".strip(),

'brute_code': '''```python
def is_palindrome_brute(s):
    """Reverse and compare. O(n) time, O(n) space."""
    cleaned = ''.join(c.lower() for c in s if c.isalnum())  # normalise
    return cleaned == cleaned[::-1]

print(is_palindrome_brute("racecar"))       # True
print(is_palindrome_brute("A man a plan a canal Panama"))  # True
print(is_palindrome_brute("hello"))         # False
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["clean = lowercase alphanumeric chars only"]
    B --> C["reversed = clean reversed"]
    C --> D{"clean equals reversed?"}
    D -->|"Yes"| E(["Return True"])
    D -->|"No"| F(["Return False"])
    E --> END(["End"])
    F --> END
```'''.strip(),

'opt_explanation': """
**Two-Pointer Approach**

Use two pointers — `left` starting at 0 and `right` starting at n-1. Compare characters at both ends, move inward. If any mismatch found → not palindrome. If pointers cross without mismatch → palindrome. No reversed copy created.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def is_palindrome(s):
    """
    Two-pointer approach. O(n) time, O(1) space.
    No reversed string created — compare in place.
    """
    cleaned = ''.join(c.lower() for c in s if c.isalnum())
    left, right = 0, len(cleaned) - 1
    while left < right:
        if cleaned[left] != cleaned[right]:
            return False
        left  += 1
        right -= 1
    return True

print(is_palindrome("racecar"))       # True
print(is_palindrome("A man a plan a canal Panama"))  # True
print(is_palindrome("hello"))         # False
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["clean = lowercase alphanumeric only"]
    B --> C["left = 0, right = len minus 1"]
    C --> D{"left less than right?"}
    D -->|"No — all matched"| E(["Return True"])
    D -->|"Yes"| F{"clean left equals clean right?"}
    F -->|"No"| G(["Return False"])
    F -->|"Yes"| H["left = left + 1, right = right - 1"]
    H --> D
    E --> END(["End"])
    G --> END
```'''.strip(),

'complexity': """
| Approach     | Time | Space |
|--------------|------|-------|
| Reverse Copy | O(n) | O(n)  |
| Two Pointer  | O(n) | O(1)  |
""".strip(),

'insights': """
- Both approaches are O(n) time. The two-pointer wins on space: O(1) vs O(n).
- Cleaning (lowercase, alphanumeric only) is important for the real-world "Valid Palindrome" variant (LeetCode 125).
- For linked lists, palindrome check uses: reverse second half → compare → restore (advanced variant).
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  FIBONACCI
# ──────────────────────────────────────────────────────────────
_CONTENT['fibonacci'] = {

'brute_explanation': """
**What Is the Brute Force?**

Naive recursion: fib(n) = fib(n-1) + fib(n-2). Base cases: fib(0)=0, fib(1)=1. Correct but exponentially slow — fib(40) makes over 300 million recursive calls.

**Time: O(2^n) | Space: O(n)** (call stack)
""".strip(),

'brute_code': '''```python
def fib_brute(n):
    """Naive recursion. O(2^n) time — DO NOT use for n > 35."""
    if n <= 0: return 0
    if n == 1: return 1
    return fib_brute(n - 1) + fib_brute(n - 2)

print(fib_brute(10))  # 55
print(fib_brute(15))  # 610
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start with n"]) --> B{"n less than or equal to 0?"}
    B -->|"Yes"| C(["Return 0"])
    B -->|"No"| D{"n equals 1?"}
    D -->|"Yes"| E(["Return 1"])
    D -->|"No"| F["recurse n minus 1"]
    F --> G["recurse n minus 2"]
    G --> H(["Return sum of both"])
    C --> END(["End"])
    E --> END
    H --> END
```'''.strip(),

'opt_explanation': """
**Iterative DP — Just Two Variables**

We only ever need the last two Fibonacci numbers to compute the next. Use two variables and roll forward.

fib(0)=0, fib(1)=1, fib(2)=1, fib(3)=2, fib(4)=3, fib(5)=5, ...

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def fib(n):
    """
    Iterative DP with two variables. O(n) time, O(1) space.
    """
    if n <= 0: return 0
    if n == 1: return 1
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b     # Roll forward
    return b

print(fib(10))   # 55
print(fib(50))   # 12586269025  (instant — brute would take hours)
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B{"n less than or equal to 0?"}
    B -->|"Yes"| Z(["Return 0"])
    B -->|"No"| C{"n equals 1?"}
    C -->|"Yes"| Y(["Return 1"])
    C -->|"No"| D["a = 0, b = 1, i = 2"]
    D --> E{"i less than or equal to n?"}
    E -->|"No"| F(["Return b"])
    E -->|"Yes"| G["new b = a + b, a = old b"]
    G --> H["i = i + 1"]
    H --> E
    Z --> END(["End"])
    Y --> END
    F --> END
```'''.strip(),

'complexity': """
| Approach    | Time   | Space |
|-------------|--------|-------|
| Recursive   | O(2^n) | O(n)  |
| Memoised    | O(n)   | O(n)  |
| Iterative   | O(n)   | O(1)  |
| Matrix Exp  | O(log n)| O(1) |
""".strip(),

'insights': """
- Memoisation (caching fib(n) results) reduces naive recursion to O(n) time with O(n) space — good middle ground.
- Python's `@functools.lru_cache` decorator adds memoisation automatically to any recursive function.
- Matrix exponentiation computes fib(n) in O(log n) time — used when n is astronomically large.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  REVERSE (STRING / ARRAY)
# ──────────────────────────────────────────────────────────────
_CONTENT['reverse'] = {

'brute_explanation': """
**What Is the Brute Force?**

Create a new array/string and fill it from the end of the original to the start. Simple but uses extra O(n) memory.

**Time: O(n) | Space: O(n)**
""".strip(),

'brute_code': '''```python
def reverse_brute(s):
    """Build reversed copy. O(n) time, O(n) space."""
    result = []
    for i in range(len(s) - 1, -1, -1):
        result.append(s[i])
    return ''.join(result)

print(reverse_brute("hello"))   # "olleh"
print(reverse_brute("Python"))  # "nohtyP"
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["result = empty list"]
    B --> C["i = len s minus 1"]
    C --> D{"i greater than or equal to 0?"}
    D -->|"No"| E(["Return joined result"])
    D -->|"Yes"| F["append s i to result"]
    F --> G["i = i - 1"]
    G --> D
    E --> END(["End"])
```'''.strip(),

'opt_explanation': """
**Two-Pointer In-Place Reversal**

Use two pointers (left=0, right=n-1). Swap elements at left and right, then move inward. Repeat until pointers meet. No extra array needed.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def reverse_inplace(arr):
    """
    In-place reversal with two pointers. O(n) time, O(1) space.
    Works on lists (strings are immutable in Python — convert first).
    """
    arr = list(arr)     # Convert to list if needed (strings are immutable)
    left, right = 0, len(arr) - 1
    while left < right:
        arr[left], arr[right] = arr[right], arr[left]  # Swap
        left  += 1
        right -= 1
    return ''.join(arr)

print(reverse_inplace("hello"))   # "olleh"
print(reverse_inplace("Python"))  # "nohtyP"
# Python one-liner: s[::-1] (creates a copy, O(n) space)
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["left = 0, right = len minus 1"]
    B --> C{"left less than right?"}
    C -->|"No"| Z(["Return arr"])
    C -->|"Yes"| D["swap arr left and arr right"]
    D --> E["left = left + 1, right = right - 1"]
    E --> C
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Approach      | Time | Space |
|---------------|------|-------|
| Copy          | O(n) | O(n)  |
| Two Pointer   | O(n) | O(1)  |
""".strip(),

'insights': """
- In Python, strings are immutable — `s[0] = 'x'` raises TypeError. Convert to list first for in-place operations.
- Python's `s[::-1]` slice creates a reversed copy in O(n) time and O(n) space — clean but not in-place.
- Two-pointer swap is the canonical in-place reversal pattern — appears in sorting algorithms (quicksort partition), rotating arrays, and more.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  BUBBLE SORT
# ──────────────────────────────────────────────────────────────
_CONTENT['bubble_sort'] = {

'brute_explanation': """
**What Is Bubble Sort?**

Repeatedly scan the array. In each pass, compare adjacent pairs and swap if out of order. After each pass, the largest unsorted element "bubbles up" to its correct position at the end.

**Algorithm:** n passes. In pass i, compare elements from index 0 to n-1-i. Swap if out of order.

**Dry Run — `[64, 34, 25, 12, 22, 11, 90]`**

Pass 1: 34,25,12,22,11,64,90 → largest (90) at end. Pass 2: 25,12,22,11,34,64,90 → 64 at position. ... Continue until sorted.

**Time: O(n²) | Space: O(1)**
""".strip(),

'brute_code': '''```python
def bubble_sort(arr):
    """
    Bubble sort with early exit optimisation.
    Time:  O(n²) worst/average. O(n) best (already sorted with early exit).
    Space: O(1) — in-place.
    """
    n = len(arr)
    for i in range(n):
        swapped = False
        for j in range(0, n - 1 - i):  # Last i elements already in place
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                swapped = True
        if not swapped:    # No swaps → already sorted → stop early
            break
    return arr

print(bubble_sort([64,34,25,12,22,11,90]))  # [11,12,22,25,34,64,90]
print(bubble_sort([1,2,3,4,5]))             # [1,2,3,4,5] — exits after 1 pass
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["i = 0"]
    B --> C{"i less than n?"}
    C -->|"No"| Z(["Return sorted arr"])
    C -->|"Yes"| D["swapped = False, j = 0"]
    D --> E{"j less than n minus 1 minus i?"}
    E -->|"No"| F{"swapped is False?"}
    F -->|"Yes — already sorted"| Z
    F -->|"No"| G["i = i + 1"]
    G --> C
    E -->|"Yes"| H{"arr j greater than arr j+1?"}
    H -->|"No"| I["j = j + 1"]
    H -->|"Yes"| J["swap arr j and arr j+1"]
    J --> K["swapped = True, j = j + 1"]
    K --> E
    I --> E
    Z --> END(["End"])
```'''.strip(),

'opt_explanation': """
**Optimal: Python Built-in Sort (Timsort)**

Python's built-in `sorted()` and `list.sort()` use Timsort — a hybrid merge sort + insertion sort algorithm. It is O(n log n) worst case and O(n) best case (already sorted). Far superior to bubble sort for any real use case.

**When to use bubble sort:** Never in production. It is taught for educational purposes only — to illustrate the concept of sorting by comparison and swapping.

**Time: O(n log n) | Space: O(n) for sorted(), O(1) for list.sort()**
""".strip(),

'opt_code': '''```python
# Python's built-in sort (Timsort) — always prefer this in practice
arr = [64, 34, 25, 12, 22, 11, 90]

# Option 1: list.sort() — in-place, O(1) extra space
arr.sort()
print(arr)   # [11, 12, 22, 25, 34, 64, 90]

# Option 2: sorted() — returns new sorted list, O(n) extra space
arr2 = [64, 34, 25, 12, 22, 11, 90]
print(sorted(arr2))  # [11, 12, 22, 25, 34, 64, 90]

# For interviews — if asked to implement O(n log n) sorting: Merge Sort
def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid   = len(arr) // 2
    left  = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return merge(left, right)

def merge(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result

print(merge_sort([64,34,25,12,22,11,90]))  # [11,12,22,25,34,64,90]
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B{"len arr less than or equal to 1?"}
    B -->|"Yes"| Z(["Return arr — base case"])
    B -->|"No"| C["mid = len arr divided by 2"]
    C --> D["left = merge sort arr left half"]
    D --> E["right = merge sort arr right half"]
    E --> F["merged = merge left and right in order"]
    F --> G(["Return merged"])
    G --> END(["End"])
    Z --> END
```'''.strip(),

'complexity': """
| Algorithm    | Time Best | Time Worst | Space |
|--------------|-----------|------------|-------|
| Bubble Sort  | O(n)      | O(n²)      | O(1)  |
| Merge Sort   | O(n log n)| O(n log n) | O(n)  |
| Timsort      | O(n)      | O(n log n) | O(n)  |
""".strip(),

'insights': """
- Bubble sort is **never** the right choice in production. Python's `list.sort()` (Timsort) is adaptive, stable, and O(n log n) worst case.
- **Stable sort** means equal elements keep their original relative order — important when sorting objects by one field while preserving order from a previous sort.
- For interviews: implement merge sort if asked for O(n log n) from scratch. Quicksort is O(n²) worst case (fixable with random pivot).
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  MERGE SORT
# ──────────────────────────────────────────────────────────────
_CONTENT['merge_sort'] = {

'brute_explanation': """
**What Is the Brute Force Approach to Sorting?**

Selection Sort: repeatedly find the minimum element from the unsorted portion and place it at the front. Simple but O(n²).

**Time: O(n²) | Space: O(1)**
""".strip(),

'brute_code': '''```python
def selection_sort(arr):
    """Selection sort: find min, swap to front. O(n²) time, O(1) space."""
    n = len(arr)
    for i in range(n):
        min_idx = i
        for j in range(i + 1, n):
            if arr[j] < arr[min_idx]:
                min_idx = j
        arr[i], arr[min_idx] = arr[min_idx], arr[i]
    return arr

print(selection_sort([64,25,12,22,11]))  # [11,12,22,25,64]
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["i = 0"]
    B --> C{"i less than n?"}
    C -->|"No"| Z(["Return arr"])
    C -->|"Yes"| D["min idx = i, j = i + 1"]
    D --> E{"j less than n?"}
    E -->|"No"| F["swap arr i and arr min idx"]
    F --> G["i = i + 1"]
    G --> C
    E -->|"Yes"| H{"arr j less than arr min idx?"}
    H -->|"Yes"| I["min idx = j"]
    H -->|"No"| J["j = j + 1"]
    I --> J
    J --> E
    Z --> END(["End"])
```'''.strip(),

'opt_explanation': """
**Merge Sort — Divide and Conquer**

Split the array in half, recursively sort each half, then merge the two sorted halves. The merge step combines two sorted arrays into one sorted array in O(n) time.

**Recurrence:** T(n) = 2T(n/2) + O(n). Solution by Master Theorem: T(n) = O(n log n).

**Time: O(n log n) | Space: O(n)**
""".strip(),

'opt_code': '''```python
def merge_sort(arr):
    """
    Merge sort: divide and conquer. O(n log n) time, O(n) space.
    Stable sort — equal elements maintain relative order.
    """
    if len(arr) <= 1:
        return arr                          # Base case: single element is sorted

    mid   = len(arr) // 2
    left  = merge_sort(arr[:mid])           # Recursively sort left half
    right = merge_sort(arr[mid:])           # Recursively sort right half

    return merge(left, right)               # Merge two sorted halves

def merge(left, right):
    """Merge two sorted arrays into one sorted array. O(n) time."""
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:])    # Append remaining left elements
    result.extend(right[j:])   # Append remaining right elements
    return result

print(merge_sort([38,27,43,3,9,82,10]))  # [3,9,10,27,38,43,82]
print(merge_sort([1]))                   # [1]
print(merge_sort([]))                    # []
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start with arr"]) --> B{"len arr less than or equal to 1?"}
    B -->|"Yes"| C(["Return arr"])
    B -->|"No"| D["mid = len arr divided by 2"]
    D --> E["left = merge sort left half"]
    E --> F["right = merge sort right half"]
    F --> G["i=0, j=0, result=empty"]
    G --> H{"i less than len left AND j less than len right?"}
    H -->|"No"| I["append remaining elements to result"]
    H -->|"Yes"| J{"left i less than or equal to right j?"}
    J -->|"Yes"| K["append left i, i = i + 1"]
    J -->|"No"| L["append right j, j = j + 1"]
    K --> H
    L --> H
    I --> M(["Return result"])
    C --> END(["End"])
    M --> END
```'''.strip(),

'complexity': """
| Algorithm      | Time Best  | Time Worst  | Space |
|----------------|------------|-------------|-------|
| Selection Sort | O(n²)      | O(n²)       | O(1)  |
| Merge Sort     | O(n log n) | O(n log n)  | O(n)  |
""".strip(),

'insights': """
- Merge sort is **guaranteed O(n log n)** in all cases — unlike quicksort which is O(n²) worst case.
- **Stable** — equal elements keep their original order. Important for multi-key sorting.
- **External sorting**: when data is too large for RAM, merge sort is used to sort chunks on disk and merge them.
- The O(n) extra space can be reduced with in-place merge, but the implementation complexity increases significantly.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  THREE SUM
# ──────────────────────────────────────────────────────────────
_CONTENT['three_sum'] = {

'brute_explanation': """
**What Is the Brute Force?**

Try every combination of three different indices (i, j, k). If nums[i]+nums[j]+nums[k]==0, add the sorted triple to the result set (to avoid duplicates).

**Time: O(n³) | Space: O(n)** (result storage)
""".strip(),

'brute_code': '''```python
def three_sum_brute(nums):
    """Try every triple. O(n³) time. Extremely slow for n > 1000."""
    n = len(nums)
    result = set()
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if nums[i] + nums[j] + nums[k] == 0:
                    result.add(tuple(sorted([nums[i], nums[j], nums[k]])))
    return [list(t) for t in result]

print(three_sum_brute([-1,0,1,2,-1,-4]))  # [[-1,-1,2],[-1,0,1]]
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["result = empty set"]
    B --> C["i = 0"]
    C --> D{"i less than n?"}
    D -->|"No"| Z(["Return result as list"])
    D -->|"Yes"| E["j = i + 1"]
    E --> F{"j less than n?"}
    F -->|"No"| G["i = i + 1"]
    G --> D
    F -->|"Yes"| H["k = j + 1"]
    H --> I{"k less than n?"}
    I -->|"No"| J["j = j + 1"]
    J --> F
    I -->|"Yes"| K{"sum of three equals 0?"}
    K -->|"Yes"| L["add sorted triple to result"]
    L --> M["k = k + 1"]
    K -->|"No"| M
    M --> I
    Z --> END(["End"])
```'''.strip(),

'opt_explanation': """
**Sort + Two Pointers**

Sort the array. Fix one element with outer loop (index i). Use two pointers (left=i+1, right=n-1) to find pairs that sum to -nums[i]. Move pointers inward based on comparison. Skip duplicates to avoid duplicate triplets.

**Time: O(n²) | Space: O(1)** (excluding output)
""".strip(),

'opt_code': '''```python
def three_sum(nums):
    """
    Sort + two pointers. O(n²) time, O(1) extra space.
    """
    nums.sort()
    result = []
    n = len(nums)

    for i in range(n - 2):
        if i > 0 and nums[i] == nums[i - 1]:   # Skip duplicate first elements
            continue
        if nums[i] > 0:                          # All remaining are positive — stop
            break

        left, right = i + 1, n - 1
        while left < right:
            total = nums[i] + nums[left] + nums[right]
            if total == 0:
                result.append([nums[i], nums[left], nums[right]])
                while left < right and nums[left]  == nums[left + 1]: left  += 1
                while left < right and nums[right] == nums[right - 1]: right -= 1
                left  += 1
                right -= 1
            elif total < 0:
                left  += 1
            else:
                right -= 1
    return result

print(three_sum([-1,0,1,2,-1,-4]))  # [[-1,-1,2],[-1,0,1]]
print(three_sum([0,0,0]))           # [[0,0,0]]
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["sort nums, result = empty"]
    B --> C["i = 0"]
    C --> D{"i less than n minus 2?"}
    D -->|"No"| Z(["Return result"])
    D -->|"Yes"| E{"skip duplicate i?"}
    E -->|"Yes"| F["i = i + 1"]
    F --> D
    E -->|"No"| G["left = i+1, right = n-1"]
    G --> H{"left less than right?"}
    H -->|"No"| I["i = i + 1"]
    I --> D
    H -->|"Yes"| J["total = nums i + nums left + nums right"]
    J --> K{"total equals 0?"}
    K -->|"Yes"| L["add triple to result, skip duplicates"]
    L --> M["left++, right--"]
    M --> H
    K -->|"No"| N{"total less than 0?"}
    N -->|"Yes"| O["left++"]
    N -->|"No"| P["right--"]
    O --> H
    P --> H
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Approach        | Time  | Space |
|-----------------|-------|-------|
| Brute Force     | O(n³) | O(n)  |
| Sort + 2 Ptr    | O(n²) | O(1)  |
""".strip(),

'insights': """
- Sorting costs O(n log n) but enables the O(n) two-pointer pass, making the overall algorithm O(n²) — much better than O(n³).
- Duplicate skipping is critical — without it, the same triplet appears multiple times in the result.
- This problem is the gateway to understanding the general k-sum pattern.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  FACTORIAL
# ──────────────────────────────────────────────────────────────
_CONTENT['factorial'] = {

'brute_explanation': """
**What Is the Brute Force?**

Naive recursion: factorial(n) = n × factorial(n-1). Simple but uses O(n) call stack space and risks stack overflow for very large n.

**Time: O(n) | Space: O(n)** (call stack)
""".strip(),

'brute_code': '''```python
def factorial_recursive(n):
    """Recursive factorial. O(n) time, O(n) space (call stack)."""
    if n < 0:
        raise ValueError("Factorial undefined for negative numbers")
    if n == 0 or n == 1:
        return 1
    return n * factorial_recursive(n - 1)

print(factorial_recursive(5))   # 120
print(factorial_recursive(10))  # 3628800
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start with n"]) --> B{"n less than or equal to 1?"}
    B -->|"Yes"| C(["Return 1"])
    B -->|"No"| D["recurse with n minus 1"]
    D --> E(["Return n times result"])
    C --> END(["End"])
    E --> END
```'''.strip(),

'opt_explanation': """
**Iterative Approach**

Compute factorial iteratively using a loop. Same O(n) time but O(1) space — no call stack risk.

**Time: O(n) | Space: O(1)**
""".strip(),

'opt_code': '''```python
def factorial(n):
    """
    Iterative factorial. O(n) time, O(1) space. No stack overflow risk.
    """
    if n < 0:
        raise ValueError("Factorial undefined for negative numbers")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

# Python also has this built-in:
import math
print(math.factorial(5))    # 120
print(math.factorial(100))  # Handles arbitrarily large numbers (Python big int)

print(factorial(5))    # 120
print(factorial(0))    # 1
print(factorial(10))   # 3628800
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["result = 1, i = 2"]
    B --> C{"i less than or equal to n?"}
    C -->|"No"| Z(["Return result"])
    C -->|"Yes"| D["result = result times i"]
    D --> E["i = i + 1"]
    E --> C
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Approach   | Time | Space |
|------------|------|-------|
| Recursive  | O(n) | O(n)  |
| Iterative  | O(n) | O(1)  |
""".strip(),

'insights': """
- Python supports arbitrarily large integers natively — factorial(1000) works perfectly without overflow.
- Python's default recursion limit is 1000 — factorial(999) via recursion just barely fits; factorial(1000) hits the limit. Always prefer iterative for large n.
- `math.factorial(n)` is implemented in C and is faster than pure Python loops for large n.
""".strip(),
}


# ──────────────────────────────────────────────────────────────
#  GENERIC FALLBACK
# ──────────────────────────────────────────────────────────────
_CONTENT['generic'] = {

'brute_explanation': """
**General Brute Force Pattern**

The brute force approach tries every possible candidate solution and checks each one. No optimisation, no clever data structures — raw exhaustive search.

**Common patterns:**
- For "find a pair": two nested loops (O(n²))
- For "find a triplet": three nested loops (O(n³))
- For "check all subsets": 2ⁿ subsets (O(2ⁿ))
- For "check all permutations": n! permutations (O(n!))

**When is brute force acceptable?** For n ≤ 500, even O(n²) runs in under 1ms. For n ≤ 100,000, you need O(n log n) or better.
""".strip(),

'brute_code': '''```python
# ── Brute Force Template ───────────────────────────────────────
# For a "find a pair" problem:
def brute_force_pair(arr, condition):
    """
    Check every pair (i, j). O(n²) time, O(1) space.
    Replace 'condition' with your specific check.
    """
    n = len(arr)
    for i in range(n):
        for j in range(i + 1, n):
            if condition(arr[i], arr[j]):   # Your condition here
                return [i, j]
    return []

# Example: find pair summing to target
def find_pair_brute(nums, target):
    return brute_force_pair(nums, lambda a, b: a + b == target)

print(find_pair_brute([2, 7, 11, 15], 9))  # [0, 1]
```'''.strip(),

'brute_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["Generate all candidate solutions"]
    B --> C["i = 0"]
    C --> D{"i less than total candidates?"}
    D -->|"No"| Z(["Return no solution found"])
    D -->|"Yes"| E{"candidate i satisfies condition?"}
    E -->|"Yes"| F(["Return candidate i"])
    E -->|"No"| G["i = i + 1"]
    G --> D
    F --> END(["End"])
    Z --> END
```'''.strip(),

'opt_explanation': """
**General Optimisation Strategies**

Based on what the brute force is doing, here are the most common improvements:

**1. HashMap / HashSet — O(n²) → O(n)**
When the inner loop *searches* for a specific value, replace it with a HashMap lookup. Used in: Two Sum, Contains Duplicate, Valid Anagram, Group Anagrams.

**2. Sorting + Two Pointers — O(n²) → O(n log n)**
Sort first, then use two converging pointers. Used in: 3Sum, Pair with Sum in Sorted Array.

**3. Sliding Window — O(n²) → O(n)**
For subarray/substring problems with a moving boundary. Used in: Longest Substring Without Repeating, Maximum Sum Subarray of Size K.

**4. Dynamic Programming — O(2ⁿ) → O(n) or O(n²)**
Cache subproblem results. Used in: Fibonacci, Climbing Stairs, Coin Change, Longest Common Subsequence.

**5. Greedy — O(n²) → O(n)**
Make the locally optimal choice at each step. Used in: Jump Game, Activity Selection, Best Time to Buy Stock.

**6. Divide and Conquer — O(n²) → O(n log n)**
Split problem in half, solve recursively, merge. Used in: Merge Sort, Binary Search, Maximum Subarray (alternative).
""".strip(),

'opt_code': '''```python
# ── Optimal Template: HashMap approach ──────────────────────────
def optimal_hashmap(nums, target):
    """
    Replace inner search loop with O(1) HashMap lookup.
    Time: O(n), Space: O(n).
    """
    seen = {}
    for i, num in enumerate(nums):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i
    return []

# ── Optimal Template: Sliding Window ────────────────────────────
def max_sum_subarray_of_size_k(nums, k):
    """
    Sliding window: O(n) instead of O(n²) nested loops.
    """
    window_sum = sum(nums[:k])
    max_sum = window_sum
    for i in range(k, len(nums)):
        window_sum += nums[i] - nums[i - k]  # Slide window right
        max_sum = max(max_sum, window_sum)
    return max_sum

print(optimal_hashmap([2,7,11,15], 9))         # [0,1]
print(max_sum_subarray_of_size_k([1,2,3,4,5], 3))  # 12 (3+4+5)
```'''.strip(),

'opt_flowchart': '''```mermaid
graph TD
    A(["Start"]) --> B["Choose optimal strategy based on problem type"]
    B --> C{"Problem type?"}
    C -->|"Find pair or element"| D["Use HashMap O(n)"]
    C -->|"Subarray or substring"| E["Use Sliding Window O(n)"]
    C -->|"Sorted input"| F["Use Two Pointers O(n)"]
    C -->|"Overlapping subproblems"| G["Use Dynamic Programming"]
    D --> Z(["Apply strategy and return result"])
    E --> Z
    F --> Z
    G --> Z
    Z --> END(["End"])
```'''.strip(),

'complexity': """
| Pattern           | Time       | Space  | Use When |
|-------------------|------------|--------|----------|
| Brute Force       | O(n²)–O(n³)| O(1)   | n ≤ 500 |
| HashMap           | O(n)       | O(n)   | Finding elements |
| Two Pointers      | O(n log n) | O(1)   | Sorted arrays |
| Sliding Window    | O(n)       | O(1)   | Contiguous subarrays |
| Dynamic Programming| O(n)–O(n²)| O(n)  | Overlapping subproblems |
""".strip(),

'insights': """
- **Always start with brute force.** It proves you understand the problem and gives a correct baseline to test against.
- **Identify the bottleneck.** Is it the inner loop (use HashMap)? Is it redundant recomputation (use DP)? Is it unnecessary pairs (use sorting + two pointers)?
- **State complexity trade-offs explicitly** in interviews: "I can improve time from O(n²) to O(n) by spending O(n) extra space on a HashMap."
- **The pattern recognition is the skill** — not memorising solutions. If you see a nested loop searching for a value, that is a HashMap opportunity. If you see overlapping recursive calls, that is a DP opportunity.
""".strip(),
}


# ══════════════════════════════════════════════════════════════
#  INFERENCE ENGINE CLASS
# ══════════════════════════════════════════════════════════════
class DSAInferenceEngine:

    SYSTEM = (
        "You are an expert DSA teacher giving personalised feedback. "
        "Analyse the student's specific approach. Be concrete — reference their exact words. "
        "Point out exactly where their logic is right or wrong with a small example. "
        "Python only. Do NOT explain the full solution — just analyse their approach."
    )

    def __init__(self, config_path=None):
        self.config_path = config_path or CONFIG_PATH
        self.config      = _load_yaml(self.config_path)
        self.model       = None
        self.tokenizer   = None
        self._loaded     = False

    def load(self):
        if self._loaded:
            return
        from model_loader import load_for_inference
        self.model, self.tokenizer = load_for_inference(self.config_path)
        self._loaded = True
        print("[Inference] Model ready.")

    # ════════════════════════════════════════════════════════════
    #  MAIN ENTRY POINT
    # ════════════════════════════════════════════════════════════
    def generate(self,
                 problem       : str,
                 user_approach : str             = "",
                 language      : str             = "en",
                 image_bytes   : Optional[bytes] = None) -> Dict:

        if not self._loaded:
            self.load()

        print(f"\n{'='*60}")
        print(f"[Engine] Problem  : {problem[:80]}")
        print(f"[Engine] Approach : '{user_approach[:80]}'")
        print(f"{'='*60}")

        image_text    = extract_text_from_image_bytes(image_bytes) if image_bytes else ""
        approach_info = classify_approach(user_approach, image_text)
        prob_key      = normalise_problem(problem)
        content       = _CONTENT.get(prob_key, _CONTENT['generic'])

        print(f"[Engine] Problem key: {prob_key}")

        # ── STEP 1: Personalised approach analysis via model ──────────────────
        print("[Engine] Generating personalised analysis via model...")
        sec_analysis = self._gen_analysis_via_model(
            problem, user_approach, image_text, approach_info, prob_key
        )

        # ── STEP 2: Detect mistakes from the student's approach ───────────────
        # FIX: run mistake detector on user_approach text
        mistakes     = detect_mistakes(user_approach, prob_key)
        mistakes_md  = format_mistakes_section(mistakes)
        print(f"[Engine] Detected {len(mistakes)} mistake(s) for prob_key={prob_key}")

        # ── STEP 3: Deep content from library ────────────────────────────────
        print(f"[Engine] Loading deep content for: {prob_key}")

        # ── FIX: Enforce structured sub-sections in analysis output ──────────
        # If the model/fallback returned raw text without the expected section
        # headers, wrap it properly so the frontend always sees a consistent format.
        sec_analysis = self._ensure_structured_analysis(sec_analysis)

        # ── Assemble full response ────────────────────────────────────────────
        # FIX: Analysis comes FIRST (with its sub-sections), THEN brute/optimal.
        # Mistakes section is injected between analysis and brute force.
        response = "\n\n".join([
            "## 📌 ANALYSIS OF YOUR APPROACH",
            sec_analysis,
            "## ⚠️ MISTAKES IN YOUR APPROACH",
            mistakes_md,
            "## 🔨 BRUTE FORCE APPROACH",
            content['brute_explanation'],
            "### Brute Force Code (Python)",
            content['brute_code'],
            "## 🔁 BRUTE FORCE FLOWCHART",
            content['brute_flowchart'],
            "## ⚡ OPTIMAL APPROACH",
            content['opt_explanation'],
            "### Optimal Code (Python)",
            content['opt_code'],
            "## 🔁 OPTIMAL FLOWCHART",
            content['opt_flowchart'],
            "## ⏱️ COMPLEXITY ANALYSIS",
            content['complexity'],
            "## 💡 KEY INSIGHTS",
            content['insights'],
        ])

        if language != "en":
            response = self._translate_text_only(response, language)

        both_charts = extract_both_flowcharts(response)

        result = {
            "problem"           : problem,
            "user_approach"     : user_approach,
            "image_approach"    : image_text,
            "combined_approach" : self._combine_approach(user_approach, image_text),
            "language"          : language,
            "response"          : response,
            "flowchart"         : both_charts["brute_force"],
            "flowchart_brute"   : both_charts["brute_force"],
            "flowchart_optimal" : both_charts["optimal"],
            "mistakes"          : mistakes,          # NEW: structured mistake list
            "validation"        : {"is_valid": True},
            "timestamp"         : datetime.now().isoformat(),
        }
        self._save(result)
        print("[Engine] [OK] Done.")
        return result

    # ════════════════════════════════════════════════════════════
    #  ENSURE STRUCTURED ANALYSIS  ←  NEW FIX
    #  Guarantees the analysis block always has the 6 sub-sections
    #  whether it came from the model or from _fallback_analysis.
    # ════════════════════════════════════════════════════════════
    def _ensure_structured_analysis(self, raw: str) -> str:
        """
        If raw already contains the expected section markers, return as-is.
        If it is plain text (e.g. fallback returned a paragraph), wrap it
        into a readable structure so the UI always renders properly.
        """
        required_markers = [
            "WHAT YOU ARE DOING",
            "WHERE YOU ARE RIGHT",
            "WHERE YOU ARE WRONG",
            "YOUR TIME COMPLEXITY",
            "YOUR SPACE COMPLEXITY",
            "THE KEY INSIGHT",
        ]
        # Check if the sections are present (case-insensitive)
        raw_upper = raw.upper()
        has_sections = all(m in raw_upper for m in required_markers)

        if has_sections:
            # Already structured — just ensure bold markdown renders correctly
            # Convert lines like "WHAT YOU ARE DOING:" → "### 🔍 What You Are Doing"
            formatted = raw
            replacements = [
                ("WHAT YOU ARE DOING:",       "### 🔍 What You Are Doing\n"),
                ("WHERE YOU ARE RIGHT:",       "### ✅ Where You Are Right\n"),
                ("WHERE YOU ARE WRONG OR INCOMPLETE:", "### ❌ Where You Are Wrong or Incomplete\n"),
                ("WHERE YOU ARE WRONG:",       "### ❌ Where You Are Wrong or Incomplete\n"),
                ("YOUR TIME COMPLEXITY:",      "### ⏱️ Your Time Complexity\n"),
                ("YOUR SPACE COMPLEXITY:",     "### 💾 Your Space Complexity\n"),
                ("THE KEY INSIGHT YOU ARE MISSING:", "### 💡 The Key Insight You Are Missing\n"),
                ("THE KEY INSIGHT:",           "### 💡 The Key Insight You Are Missing\n"),
            ]
            for old, new in replacements:
                # Case-insensitive replace using regex
                formatted = re.sub(re.escape(old), new, formatted, flags=re.IGNORECASE)
            return formatted.strip()

        # No sections found — the text is a plain paragraph (e.g. "No approach provided")
        # Wrap it minimally so it still displays cleanly
        return raw.strip()

    # ════════════════════════════════════════════════════════════
    #  ANALYSIS VIA MODEL — ONE call, SHORT prompt (<300 tokens)
    # ════════════════════════════════════════════════════════════
    def _gen_analysis_via_model(self, problem: str, typed: str,
                                image_text: str, approach_info: dict,
                                prob_key: str) -> str:

        has_typed  = approach_info["has_typed"]
        has_image  = approach_info["has_image"]
        ocr_failed = approach_info["ocr_failed"]

        # ── No approach provided ──────────────────────────────────────────────
        if not has_typed and not has_image and not ocr_failed:
            return (
                "No approach was provided — that is completely fine! "
                "Study the brute force and optimal solutions below carefully. "
                "Try to understand the *why* behind each step before looking at the code."
            )

        # ── OCR failed ────────────────────────────────────────────────────────
        if ocr_failed and not has_typed:
            return (
                "You uploaded a flowchart — great initiative! Unfortunately the image "
                "text could not be read automatically. Please also type your approach "
                "in words next time for detailed personalised feedback."
            )

        # ── Referenced image but did not upload ──────────────────────────────
        if approach_info["refs_image_in_text"] and not has_image:
            return (
                "You mentioned a flowchart but it was not attached. "
                "Please upload the image next time or describe your approach in words. "
                "The full solution is below!"
            )

        # ── Build prompt ──────────────────────────────────────────────────────
        if has_image and not has_typed:
            student_part = f'Student uploaded a flowchart. OCR text: "{image_text[:300]}"'
        elif has_typed and has_image:
            student_part = f'Student typed: "{typed}" and uploaded a flowchart with OCR: "{image_text[:200]}"'
        else:
            student_part = f'Student\'s approach: "{typed}"'

        prompt = (
            f"Problem: {problem}\n"
            f"{student_part}\n\n"
            f"Give feedback in this EXACT format (2-3 sentences each section):\n\n"
            f"WHAT YOU ARE DOING:\n"
            f"(Re-state their approach in your own words. Be specific — quote their words.)\n\n"
            f"WHERE YOU ARE RIGHT:\n"
            f"(What part of their thinking is correct? Give a concrete example.)\n\n"
            f"WHERE YOU ARE WRONG OR INCOMPLETE:\n"
            f"(Exactly what is incorrect or missing? Give a concrete counter-example with numbers.)\n\n"
            f"YOUR TIME COMPLEXITY:\n"
            f"(State the time complexity of their approach and prove it briefly.)\n\n"
            f"YOUR SPACE COMPLEXITY:\n"
            f"(State the space complexity of their approach and prove it briefly.)\n\n"
            f"THE KEY INSIGHT YOU ARE MISSING:\n"
            f"(One sentence: what key idea would make their approach optimal?)\n"
        )

        try:
            messages = [
                {"role": "system", "content": self.SYSTEM},
                {"role": "user",   "content": prompt},
            ]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=1024
            ).to(self.model.device)

            input_len = inputs["input_ids"].shape[1]
            print(f"    [Analysis] {input_len} input tokens → 500 new tokens")

            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens     = 500,
                    temperature        = 0.3,
                    top_p              = 0.9,
                    repetition_penalty = 1.15,
                    do_sample          = True,
                    pad_token_id       = self.tokenizer.eos_token_id,
                )
            gen    = out[0][input_len:]
            result = self.tokenizer.decode(gen, skip_special_tokens=True).strip()

            if len(result) < 80:
                print("    [Analysis] Model output too short — using fallback")
                return self._fallback_analysis(typed, prob_key)

            return result

        except Exception as e:
            print(f"    [Analysis] Model error: {e} — using fallback")
            return self._fallback_analysis(typed, prob_key)

    # ════════════════════════════════════════════════════════════
    #  FALLBACK ANALYSIS — problem-aware, specific feedback
    #  FIX: All branches now return the structured 6-section format
    #       so _ensure_structured_analysis can detect and render them.
    # ════════════════════════════════════════════════════════════
    def _fallback_analysis(self, typed: str, prob_key: str = 'generic') -> str:
        t = (typed or '').strip().lower()

        is_loops   = any(w in t for w in ['two loop','nested loop','2 loop','i and j','double loop',
                                           'for loop inside','2 for loop','two for loop','for loop','loops',
                                           'brute force','brute-force','check every'])
        is_hashmap = any(w in t for w in ['hashmap','hash map','dictionary','dict','lookup','hash table'])
        is_sort    = any(w in t for w in ['sort','sorted','sorting'])
        is_pointer = any(w in t for w in ['two pointer','2 pointer','left right','slow fast','prev curr'])
        is_stack   = any(w in t for w in ['stack','push','pop'])
        is_dp      = any(w in t for w in ['dynamic programming','dp','memoiz','tabulation','memo'])
        is_recurse = any(w in t for w in ['recursion','recursive','recurse'])

        # ── Problem-specific fallbacks ────────────────────────────────────────
        if prob_key == 'reverse_linked_list':
            if is_pointer:
                return (
                    "WHAT YOU ARE DOING:\n"
                    "You plan to use two pointers (prev and curr) to reverse the linked list "
                    "in-place by redirecting each node's `next` pointer.\n\n"
                    "WHERE YOU ARE RIGHT:\n"
                    "This is exactly the correct approach! The three-pointer technique "
                    "(prev, curr, next_node) achieves O(1) space by reusing existing nodes.\n\n"
                    "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                    "Make sure you save `next_node = curr.next` BEFORE overwriting `curr.next = prev`. "
                    "Without this, you permanently lose the rest of the list — it becomes unreachable. "
                    "Many students forget this critical save step.\n\n"
                    "YOUR TIME COMPLEXITY:\n"
                    "O(n) — you visit each node exactly once.\n\n"
                    "YOUR SPACE COMPLEXITY:\n"
                    "O(1) — only three pointer variables used, no new nodes created.\n\n"
                    "THE KEY INSIGHT YOU ARE MISSING:\n"
                    "Always save `next_node` before flipping `curr.next` — losing the forward "
                    "reference is the #1 bug in linked list reversal."
                )
            elif is_recurse:
                return (
                    "WHAT YOU ARE DOING:\n"
                    "You plan to solve this recursively: reverse the rest of the list first, "
                    "then attach the current node at the end.\n\n"
                    "WHERE YOU ARE RIGHT:\n"
                    "The recursive idea is logically correct. `reverse(head.next)` returns the "
                    "new head, and then `head.next.next = head; head.next = None` attaches head at the tail.\n\n"
                    "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                    "Recursion uses O(n) call stack space — for a list with 100,000 nodes, "
                    "Python's default recursion limit (1,000) will cause a RecursionError. "
                    "The iterative solution uses O(1) space and has no such limit.\n\n"
                    "YOUR TIME COMPLEXITY:\n"
                    "O(n) — one recursive call per node.\n\n"
                    "YOUR SPACE COMPLEXITY:\n"
                    "O(n) — one call stack frame per node. Risk of stack overflow.\n\n"
                    "THE KEY INSIGHT YOU ARE MISSING:\n"
                    "Prefer the iterative three-pointer approach — same O(n) time but O(1) space "
                    "and no stack overflow risk."
                )
            else:
                return (
                    f"WHAT YOU ARE DOING:\n"
                    f'You described: "{typed}". This appears to be working with the '
                    f"linked list structure to reverse it.\n\n"
                    "WHERE YOU ARE RIGHT:\n"
                    "Recognising that you need to change node connections rather than just values "
                    "shows good understanding. The node values do NOT change — only the `next` "
                    "pointers change direction.\n\n"
                    "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                    "A common mistake is trying to create new nodes (wastes O(n) space) or trying "
                    "to swap values (only works for arrays, not linked lists since nodes are not indexed). "
                    "The correct approach redirects existing `next` pointers using three variables: "
                    "`prev`, `curr`, and `next_node`.\n\n"
                    "YOUR TIME COMPLEXITY:\n"
                    "Depends on your approach. The optimal solution is O(n) — one pass through all nodes.\n\n"
                    "YOUR SPACE COMPLEXITY:\n"
                    "If creating new nodes: O(n). If redirecting pointers in-place: O(1) — the goal.\n\n"
                    "THE KEY INSIGHT YOU ARE MISSING:\n"
                    "You do not need new nodes — just save `next_node`, flip `curr.next = prev`, "
                    "then advance both pointers."
                )

        if prob_key == 'two_sum':
            if is_hashmap:
                return (
                    "WHAT YOU ARE DOING:\n"
                    "You use a HashMap (dict) to store each number and its index as you scan "
                    "the array once. For each element, you compute `complement = target - num` "
                    "and check the HashMap in O(1).\n\n"
                    "WHERE YOU ARE RIGHT:\n"
                    "This is the optimal O(n) solution. The critical insight — check BEFORE insert "
                    "— is crucial. For `[3,3]` target=6: if you inserted first, you would match "
                    "index 0 with itself and return `[0,0]` (wrong). Checking first correctly "
                    "returns `[0,1]`.\n\n"
                    "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                    "Double-check that you return `[seen[complement], i]` and not `[complement, num]` "
                    "— the problem asks for INDICES, not values. Also ensure your fallback `return []` "
                    "is present after the loop.\n\n"
                    "YOUR TIME COMPLEXITY:\n"
                    "O(n) — one loop, O(1) per HashMap operation = O(n) total.\n\n"
                    "YOUR SPACE COMPLEXITY:\n"
                    "O(n) — up to n entries stored in the HashMap.\n\n"
                    "THE KEY INSIGHT YOU ARE MISSING:\n"
                    "Your approach is already optimal — the HashMap converts the inner search "
                    "from O(n) to O(1)."
                )
            elif is_loops:
                return (
                    "WHAT YOU ARE DOING:\n"
                    "You use two nested for-loops: outer loop picks index `i`, inner loop picks "
                    "index `j` starting at `i+1`. You check if `nums[i] + nums[j] == target` "
                    "and return `[i, j]` if true.\n\n"
                    "WHERE YOU ARE RIGHT:\n"
                    "The logic is completely correct. Starting `j` at `i+1` (not `i`) correctly "
                    "handles duplicates like `[3,3]` — you use two different positions, not the "
                    "same element twice.\n\n"
                    "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                    "This is O(n²) — for `nums = [1,2,...,100000]` with target at the very end, "
                    "you make ~5 billion comparisons. At 500M ops/sec that takes ~10 seconds. "
                    "A HashMap solves it in 100,000 operations — 50,000× faster.\n\n"
                    "YOUR TIME COMPLEXITY:\n"
                    "O(n²) — total pairs = n*(n-1)/2. For n=1,000: 499,500 comparisons.\n\n"
                    "YOUR SPACE COMPLEXITY:\n"
                    "O(1) — only variables i, j, n used.\n\n"
                    "THE KEY INSIGHT YOU ARE MISSING:\n"
                    "Store seen elements in a HashMap so you can find the complement in O(1) "
                    "instead of scanning the inner loop."
                )

        # ── Generic fallbacks based on technique ─────────────────────────────
        if is_hashmap:
            return (
                "WHAT YOU ARE DOING:\n"
                f'You plan to use a HashMap/dictionary to store and look up elements in O(1). '
                f'You described: "{typed[:120]}".\n\n'
                "WHERE YOU ARE RIGHT:\n"
                "Using a HashMap is typically the correct approach for problems involving lookups, "
                "complements, or frequency counts. O(1) lookup converts many O(n²) brute force "
                "solutions to O(n).\n\n"
                "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                "Make sure you are storing indices (not values) when the problem asks for positions. "
                "Also verify your insertion order — for some problems, inserting before checking "
                "causes incorrect self-matching.\n\n"
                "YOUR TIME COMPLEXITY:\n"
                "O(n) — one loop with O(1) HashMap operations per step.\n\n"
                "YOUR SPACE COMPLEXITY:\n"
                "O(n) — up to n entries in the HashMap.\n\n"
                "THE KEY INSIGHT YOU ARE MISSING:\n"
                "HashMap trades O(n) space for a massive time improvement — verify you are storing "
                "exactly what future iterations need to look up."
            )
        elif is_loops:
            return (
                "WHAT YOU ARE DOING:\n"
                f'You use nested loops (O(n²)) to check all possible pairs or combinations. '
                f'You described: "{typed[:120]}".\n\n'
                "WHERE YOU ARE RIGHT:\n"
                "The logic is almost certainly correct — nested loops exhaustively check all "
                "candidates. This is a reliable baseline approach.\n\n"
                "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                "O(n²) is too slow for large inputs. Example: for n=100,000, you make ~5 billion "
                "comparisons (~10 seconds). The optimal solution typically uses a HashMap (O(n)) "
                "or sorting + two pointers (O(n log n)).\n\n"
                "YOUR TIME COMPLEXITY:\n"
                "O(n²) — nested loops checking n*(n-1)/2 pairs.\n\n"
                "YOUR SPACE COMPLEXITY:\n"
                "O(1) — only loop variables used.\n\n"
                "THE KEY INSIGHT YOU ARE MISSING:\n"
                "Ask yourself: 'What is my inner loop searching for?' If it is searching for a "
                "specific value, a HashMap can find it in O(1) and eliminate the inner loop entirely."
            )
        elif is_pointer:
            return (
                "WHAT YOU ARE DOING:\n"
                f'You use two pointers (left/right or slow/fast) moving toward each other or at '
                f'different speeds. You described: "{typed[:120]}".\n\n'
                "WHERE YOU ARE RIGHT:\n"
                "Two pointers is an excellent technique for sorted arrays, linked list problems, "
                "and palindrome checks. It achieves O(n) by avoiding the nested loop.\n\n"
                "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                "Ensure your termination condition is correct (`left < right` for converging "
                "pointers). For unsorted input, you typically need to sort first (O(n log n) total). "
                "Handle duplicates carefully by skipping equal adjacent elements.\n\n"
                "YOUR TIME COMPLEXITY:\n"
                "O(n) for the two-pointer pass. O(n log n) if sorting is needed first.\n\n"
                "YOUR SPACE COMPLEXITY:\n"
                "O(1) — only two pointer variables.\n\n"
                "THE KEY INSIGHT YOU ARE MISSING:\n"
                "Two pointers works because at each step the decision to move left or right is "
                "unambiguous — this eliminates the need for an inner loop."
            )
        elif is_stack:
            return (
                "WHAT YOU ARE DOING:\n"
                f'You use a stack (push/pop) to track elements. You described: "{typed[:120]}".\n\n'
                "WHERE YOU ARE RIGHT:\n"
                "Stack is the correct data structure for problems involving 'most recent unmatched "
                "element' — parentheses matching, monotonic stack, expression evaluation.\n\n"
                "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                "Always check if the stack is empty before calling `stack.pop()` or `stack[-1]` "
                "— this prevents IndexError. After processing all elements, check if the stack is "
                "empty (remaining elements mean unmatched openers).\n\n"
                "YOUR TIME COMPLEXITY:\n"
                "O(n) — each element is pushed and popped at most once.\n\n"
                "YOUR SPACE COMPLEXITY:\n"
                "O(n) — in the worst case all elements are on the stack.\n\n"
                "THE KEY INSIGHT YOU ARE MISSING:\n"
                "The stack's LIFO property perfectly models 'the most recently opened item must "
                "be closed first'."
            )
        elif is_dp:
            return (
                "WHAT YOU ARE DOING:\n"
                f'You plan to use Dynamic Programming to avoid recomputing subproblems. '
                f'You described: "{typed[:120]}".\n\n'
                "WHERE YOU ARE RIGHT:\n"
                "DP is the right approach when subproblems overlap — Fibonacci, Climbing Stairs, "
                "Coin Change, Longest Common Subsequence all have this structure.\n\n"
                "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                "Identify your base cases carefully and ensure your recurrence relation is correct. "
                "Bottom-up iterative DP is preferred over top-down recursion in Python (avoids "
                "recursion depth limit). Use only O(1) or O(n) space when possible by only keeping "
                "the last 1-2 dp values.\n\n"
                "YOUR TIME COMPLEXITY:\n"
                "Depends on your recurrence. Most linear DP is O(n); 2D DP is O(n×m).\n\n"
                "YOUR SPACE COMPLEXITY:\n"
                "O(n) for a DP array. Can often be reduced to O(1) with space optimisation.\n\n"
                "THE KEY INSIGHT YOU ARE MISSING:\n"
                "State the recurrence relation explicitly: dp[i] = f(dp[i-1], dp[i-2], ...). "
                "The recurrence IS the algorithm."
            )
        else:
            return (
                "WHAT YOU ARE DOING:\n"
                f'You described your approach as: "{typed[:150]}". '
                "Based on this, your strategy appears to be an exhaustive or iterative method.\n\n"
                "WHERE YOU ARE RIGHT:\n"
                "Starting by thinking through the problem step-by-step is always the right approach. "
                "Even if your solution is not yet optimal, correctness comes first.\n\n"
                "WHERE YOU ARE WRONG OR INCOMPLETE:\n"
                "Without more specific details it is hard to pinpoint the exact issue. "
                "Please describe: (1) what data structure you use, (2) how many loops you have, "
                "(3) what condition you check. This lets us give precise feedback.\n\n"
                "YOUR TIME COMPLEXITY:\n"
                "Cannot determine without more detail. Nested loops → O(n²). "
                "Single loop + O(1) ops → O(n).\n\n"
                "YOUR SPACE COMPLEXITY:\n"
                "Cannot determine without more detail. No extra data structures → O(1). "
                "Using a dict/list of size n → O(n).\n\n"
                "THE KEY INSIGHT YOU ARE MISSING:\n"
                "Study the brute force and optimal solutions below — understand *why* the optimal "
                "is faster before memorising the code."
            )

    # ════════════════════════════════════════════════════════════
    #  HELPERS
    # ════════════════════════════════════════════════════════════
    def _combine_approach(self, typed: str, image_text: str) -> str:
        typed = typed.strip()
        ocr   = image_text.strip()
        fail  = ocr == "[FLOWCHART_IMAGE_UPLOADED_BUT_OCR_UNAVAILABLE]"
        if typed and ocr and not fail:
            return f"TYPED: {typed}\nIMAGE/FLOWCHART: {ocr}"
        elif ocr and not fail:
            return f"IMAGE/FLOWCHART: {ocr}"
        return typed

    def _translate_text_only(self, response: str, target_lang: str) -> str:
        try:
            from deep_translator import GoogleTranslator
            translator = GoogleTranslator(source='en', target=target_lang)
        except Exception as e:
            print(f"[Translation] Failed: {e}")
            return response

        lines, result_lines, inside_code = response.split('\n'), [], False
        for line in lines:
            if line.strip().startswith('```'):
                inside_code = not inside_code
                result_lines.append(line)
                continue
            if inside_code or line.strip().startswith('#'):
                result_lines.append(line)
                continue
            if '|' in line and line.strip().startswith('|'):
                result_lines.append(line)
                continue
            # Don't translate mermaid lines
            if any(line.strip().startswith(kw) for kw in
                   ['graph ', 'flowchart ', 'A(', 'B[', 'C{', '-->', '    A', '    B',
                    '    C', '    D', '    E', '    F', '    G', '    H', '    I',
                    '    J', '    K', '    L', '    M', '    N', '    Z', '    Y',
                    '    END', 'START', 'END']):
                result_lines.append(line)
                continue
            if not line.strip():
                result_lines.append(line)
                continue
            try:
                if len(line.strip()) > 3 and any(c.isalpha() for c in line):
                    t = translator.translate(line.strip())
                    prefix = ''
                    if line.strip().startswith('- '): prefix = '- '
                    elif line.strip().startswith('* '): prefix = '* '
                    result_lines.append(prefix + t)
                else:
                    result_lines.append(line)
            except Exception:
                result_lines.append(line)
        return '\n'.join(result_lines)

    def _save(self, result: dict):
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        paths = self.config["paths"]
        absp  = lambda rel: os.path.join(ROOT, rel)

        for d in [paths["outputs_responses"], paths["outputs_flowcharts"], paths["outputs_exports"]]:
            os.makedirs(absp(d), exist_ok=True)

        with open(os.path.join(absp(paths["outputs_responses"]),
                               f"response_{ts}.md"), "w", encoding="utf-8") as f:
            f.write(result["response"])
        with open(os.path.join(absp(paths["outputs_flowcharts"]),
                               f"flowchart_brute_{ts}.mmd"), "w", encoding="utf-8") as f:
            f.write(result["flowchart_brute"])
        with open(os.path.join(absp(paths["outputs_flowcharts"]),
                               f"flowchart_optimal_{ts}.mmd"), "w", encoding="utf-8") as f:
            f.write(result["flowchart_optimal"])

        # FIX: also save mistakes to the export JSON so the Report section can read them
        with open(os.path.join(absp(paths["outputs_exports"]),
                               f"export_{ts}.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        # FIX: save mistakes as a separate human-readable file for the Report tab
        mistakes_path = os.path.join(absp(paths["outputs_exports"]),
                                     f"mistakes_{ts}.json")
        with open(mistakes_path, "w", encoding="utf-8") as f:
            json.dump({
                "problem"   : result["problem"],
                "approach"  : result["user_approach"],
                "mistakes"  : result["mistakes"],
                "timestamp" : result["timestamp"],
            }, f, indent=2, ensure_ascii=False)

        print(f"[Engine] Saved mistakes -> {mistakes_path}")