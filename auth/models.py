# =============================================================
# FILE        : auth/models.py
# DESCRIPTION : Schema helper functions for users and mistakes
#               collections. No ORM — pure dict-based MongoDB
#               documents with validation helpers.
# =============================================================

import bcrypt
from datetime import datetime
from .db      import ObjectId


# ═════════════════════════════════════════════════════════════
#  USER SCHEMA
# ═════════════════════════════════════════════════════════════

def create_user_document(username: str,
                          email   : str,
                          password: str) -> dict:
    """
    Creates a new user document ready to insert into MongoDB.

    Args:
        username : Unique display name
        email    : Unique email address
        password : Plain text password (will be hashed)

    Returns:
        dict : MongoDB-ready user document
    """
    # Hash password with bcrypt (salt rounds = 12)
    hashed = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt(rounds=12)
    )

    return {
        "username"        : username.strip().lower(),
        "email"           : email.strip().lower(),
        "password_hash"   : hashed,
        "created_at"      : datetime.utcnow(),
        "last_login"      : None,
        "total_problems"  : 0,       # incremented on each generate
        "total_mistakes"  : 0,       # incremented on each mistake saved
    }


def verify_password(plain_password: str,
                    hashed_password) -> bool:
    """
    Verifies plain text password against stored bcrypt hash.

    Args:
        plain_password  : Password entered by user
        hashed_password : Hash stored in MongoDB

    Returns:
        bool : True if password matches
    """
    return bcrypt.checkpw(
        plain_password.encode("utf-8"),
        hashed_password
    )


def serialize_user(user_doc: dict) -> dict:
    """
    Converts MongoDB user document to JSON-safe dict.
    Removes sensitive fields (password_hash).

    Args:
        user_doc : Raw MongoDB document

    Returns:
        dict : Safe user info for frontend
    """
    return {
        "id"             : str(user_doc["_id"]),
        "username"       : user_doc["username"],
        "email"          : user_doc["email"],
        "created_at"     : user_doc["created_at"].isoformat(),
        "total_problems" : user_doc.get("total_problems", 0),
        "total_mistakes" : user_doc.get("total_mistakes", 0),
    }


# ═════════════════════════════════════════════════════════════
#  MISTAKE SCHEMA
# ═════════════════════════════════════════════════════════════

def create_mistake_document(user_id     : str,
                             problem     : str,
                             user_approach: str,
                             mistake_type: str,
                             description : str,
                             suggestion  : str) -> dict:
    """
    Creates a new mistake document ready to insert into MongoDB.

    Args:
        user_id       : MongoDB ObjectId string of the user
        problem       : The DSA problem statement
        user_approach : What the user tried
        mistake_type  : Category e.g. 'Wrong Complexity',
                        'Logic Error', 'No Approach'
        description   : What exactly was wrong
        suggestion    : What they should do instead

    Returns:
        dict : MongoDB-ready mistake document
    """
    return {
        "user_id"       : ObjectId(user_id),
        "problem"       : problem[:500],        # cap at 500 chars
        "user_approach" : user_approach[:500],
        "mistake_type"  : mistake_type,
        "description"   : description[:1000],
        "suggestion"    : suggestion[:500],
        "timestamp"     : datetime.utcnow(),
        "reviewed"      : False,                # for future use
    }


def serialize_mistake(mistake_doc: dict) -> dict:
    """
    Converts MongoDB mistake document to JSON-safe dict.

    Args:
        mistake_doc : Raw MongoDB document

    Returns:
        dict : Safe mistake info for frontend
    """
    return {
        "id"            : str(mistake_doc["_id"]),
        "problem"       : mistake_doc.get("problem",      ""),
        "user_approach" : mistake_doc.get("user_approach",""),
        "mistake_type"  : mistake_doc.get("mistake_type", ""),
        "description"   : mistake_doc.get("description",  ""),
        "suggestion"    : mistake_doc.get("suggestion",   ""),
        "timestamp"     : mistake_doc["timestamp"].isoformat(),
        "reviewed"      : mistake_doc.get("reviewed", False),
    }


# ═════════════════════════════════════════════════════════════
#  MISTAKE TYPE DETECTOR
#  Called after LLM generates response to auto-categorize
#  what kind of mistake the user made.
# ═════════════════════════════════════════════════════════════

def detect_mistake_type(user_approach: str,
                         llm_response : str) -> dict:
    """
    Automatically detects mistake type and extracts
    description + suggestion from LLM response.

    Args:
        user_approach : What the user typed/uploaded
        llm_response  : Full LLM generated response text

    Returns:
        dict with keys: mistake_type, description, suggestion
    """
    response_lower = llm_response.lower()
    approach_lower = user_approach.lower() if user_approach else ""

    # ── No approach given ──
    if not user_approach.strip():
        return {
            "mistake_type" : "No Approach Provided",
            "description"  : "User did not provide any approach.",
            "suggestion"   : "Always try to write your approach "
                             "before looking at the solution.",
        }

    # ══════════════════════════════════════════════════════════
    #  STEP 1: Check for NEGATIVE signals first
    #  These indicate the approach is wrong/incomplete
    #  Must run BEFORE any "Fully Correct" checks
    # ══════════════════════════════════════════════════════════

    # ── Negative keywords in LLM response ──
    negative_signals = [
        "wrong", "incorrect", "mistake", "error in",
        "that is not right", "does not work", "will not work",
        "won't work", "not correct", "is incomplete",
        "incomplete approach", "missing", "you need",
        "you also need", "you must also", "not enough",
        "only initializ", "only declar", "only one pointer",
        "need both", "need two", "you forgot",
        "but you", "however you", "but your",
        "fails", "would fail", "will fail",
    ]
    has_negative = any(sig in response_lower for sig in negative_signals)

    # ── Incomplete approach signals in the user's input ──
    incomplete_signals = [
        "only", "just", "nothing else", "that's it",
        "thats it", "don't know", "dont know", "not sure",
        "i think", "maybe", "i guess",
        "i = 0", "j = 0", "int i", "int j",
    ]
    user_seems_incomplete = any(sig in approach_lower for sig in incomplete_signals)

    # If LLM says something negative → it's a logic error
    if has_negative:
        return {
            "mistake_type" : "Logic Error",
            "description"  : "User's approach had a logical mistake "
                             "or was incomplete.",
            "suggestion"   : "Review the full solution — check what "
                             "steps you missed or got wrong.",
        }

    # If user explicitly says "only X nothing else" → incomplete
    if user_seems_incomplete:
        # But first check if LLM explicitly says it's correct
        explicit_correct = [
            "your approach is correct", "approach is right",
            "correct approach", "well done", "great approach",
            "your approach is optimal", "approach is efficient",
        ]
        if not any(sig in response_lower for sig in explicit_correct):
            return {
                "mistake_type" : "Incomplete Approach",
                "description"  : "User's approach mentions the right idea "
                                 "but is missing key implementation details.",
                "suggestion"   : "You identified the right technique, but "
                                 "describe the full algorithm — both pointers, "
                                 "loop conditions, and edge cases.",
            }

    # ── Wrong complexity ──
    if any(kw in approach_lower for kw in
           ["nested loop", "two loop", "o(n^2)", "o(n2)",
            "brute force", "check every"]):
        if any(kw in response_lower for kw in
               ["hashmap", "hash map", "o(n) time", "optimal"]):
            return {
                "mistake_type" : "Suboptimal — Used Brute Force",
                "description"  : "User chose O(n²) nested loop approach "
                                 "when an O(n) HashMap solution exists.",
                "suggestion"   : "Use a HashMap for O(1) lookup to reduce "
                                 "time complexity from O(n²) to O(n).",
            }

    # ── Correct but not optimal ──
    if any(kw in response_lower for kw in
           ["correct but", "works but", "not optimal",
            "can be improved", "better approach"]):
        return {
            "mistake_type" : "Correct but Not Optimal",
            "description"  : "User's approach produces correct results "
                             "but uses more time/space than necessary.",
            "suggestion"   : "Learn the optimal technique mentioned "
                             "in the solution (HashMap, Two Pointer, etc.).",
        }

    # ── Off by one ──
    if any(kw in approach_lower for kw in
           ["i+1", "i-1", "n-1", "n+1", "off by"]):
        return {
            "mistake_type" : "Possible Off-By-One Error",
            "description"  : "User's approach may have index boundary issues.",
            "suggestion"   : "Carefully check loop start and end conditions.",
        }

    # ══════════════════════════════════════════════════════════
    #  STEP 2: Check for POSITIVE signals (only if no negatives)
    # ══════════════════════════════════════════════════════════

    # ── Check if approach is correct (explicit positive signals) ──
    correct_signals = [
        "your approach is correct", "approach is right",
        "good approach", "correct approach", "well done",
        "your solution works", "approach works correctly",
        "correct solution", "right approach",
        "your approach is optimal", "approach is efficient",
    ]
    if any(sig in response_lower for sig in correct_signals):
        return {
            "mistake_type" : "Fully Correct",
            "description"  : "User's approach is correct and was validated.",
            "suggestion"   : "Excellent work! Keep solving more problems.",
        }

    # ── Check if user's technique matches the optimal one ──
    optimal_keywords = [
        "hashmap", "hash map", "hash table", "dictionary",
        "two pointer", "two-pointer", "sliding window",
        "binary search", "divide and conquer", "dynamic programming",
        "dp", "memoization", "greedy", "bfs", "dfs",
        "stack", "queue", "heap", "priority queue",
        "trie", "graph", "topological", "union find",
    ]
    user_uses_optimal = any(kw in approach_lower for kw in optimal_keywords)
    response_mentions_optimal = any(kw in response_lower for kw in optimal_keywords)

    if user_uses_optimal and response_mentions_optimal:
        for kw in optimal_keywords:
            if kw in approach_lower and kw in response_lower:
                return {
                    "mistake_type" : "Fully Correct",
                    "description"  : "User's approach matches the optimal solution.",
                    "suggestion"   : "Great job! Your approach is correct and optimal.",
                }

    # ── Default: approach was given, no specific mistake detected ──
    return {
        "mistake_type" : "Approach Reviewed",
        "description"  : "User provided an approach that was analyzed.",
        "suggestion"   : "Keep practicing — review the optimal solution.",
    }

