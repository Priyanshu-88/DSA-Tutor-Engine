# =============================================================
# FILE        : auth/mistakes_routes.py
# DESCRIPTION : Flask Blueprint for user mistakes tracking.
#               Saves, retrieves and manages mistakes per user.
#
# ENDPOINTS:
#   POST   /mistakes/add       — Save a new mistake
#   GET    /mistakes/get       — Get all mistakes for user
#   GET    /mistakes/summary   — Get mistake type summary
#   DELETE /mistakes/clear     — Clear all mistakes for user
# =============================================================

from flask              import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from .db                import ObjectId
from datetime           import datetime

from .db     import get_mistakes_collection, get_users_collection
from .models import (
    create_mistake_document,
    serialize_mistake,
    detect_mistake_type,
)

# ── Blueprint Definition ──────────────────────────────────────
mistakes_bp = Blueprint("mistakes", __name__, url_prefix="/mistakes")


# ═════════════════════════════════════════════════════════════
#  ROUTE : POST /mistakes/add
# ═════════════════════════════════════════════════════════════

@mistakes_bp.route("/add", methods=["POST"])
@jwt_required()
def add_mistake():
    """
    Saves a new mistake entry for the logged-in user.
    Called automatically after each /generate response.

    Request JSON:
        {
            "problem"      : "2 sum problem",
            "user_approach": "I would use nested loops",
            "llm_response" : "...full LLM response..."
        }

    Response JSON (success 201):
        {
            "message"  : "Mistake saved.",
            "mistake"  : { ...mistake info... }
        }
    """
    try:
        user_id = get_jwt_identity()
        data    = request.get_json(force=True)

        problem      = data.get("problem",       "").strip()
        user_approach = data.get("user_approach", "").strip()
        llm_response  = data.get("llm_response",  "").strip()

        # ── Validate ─────────────────────────────────────────
        if not problem:
            return jsonify({"error": "Problem is required."}), 400

        # ── Auto-detect mistake type from LLM response ───────
        mistake_info = detect_mistake_type(user_approach, llm_response)

        # ── Create mistake document ──────────────────────────
        mistake_doc = create_mistake_document(
            user_id      = user_id,
            problem      = problem,
            user_approach = user_approach,
            mistake_type  = mistake_info["mistake_type"],
            description   = mistake_info["description"],
            suggestion    = mistake_info["suggestion"],
        )

        # ── Insert into mistakes collection ──────────────────
        mistakes   = get_mistakes_collection()
        result     = mistakes.insert_one(mistake_doc)
        inserted   = mistakes.find_one({"_id": result.inserted_id})

        # ── Update user's total_mistakes counter ─────────────
        users = get_users_collection()
        users.update_one(
            {"_id": ObjectId(user_id)},
            {
                "$inc": {
                    "total_mistakes" : 1,
                    "total_problems" : 1,
                }
            }
        )

        print(f"[Mistakes] [OK] Saved mistake for user {user_id}: "
              f"{mistake_info['mistake_type']}")

        return jsonify({
            "message" : "Mistake saved.",
            "mistake" : serialize_mistake(inserted),
        }), 201

    except Exception as e:
        print(f"[Mistakes] [ERROR] Add mistake error: {e}")
        return jsonify({"error": "Could not save mistake."}), 500


# ═════════════════════════════════════════════════════════════
#  ROUTE : GET /mistakes/get
# ═════════════════════════════════════════════════════════════

@mistakes_bp.route("/get", methods=["GET"])
@jwt_required()
def get_mistakes():
    """
    Returns all mistakes for the logged-in user.
    Sorted by most recent first.

    Query params (optional):
        ?limit=20    — Number of mistakes to return (default 50)
        ?skip=0      — Pagination offset (default 0)

    Response JSON (success 200):
        {
            "mistakes" : [ ...list of mistake objects... ],
            "total"    : 42
        }
    """
    try:
        user_id = get_jwt_identity()
        limit   = int(request.args.get("limit", 50))
        skip    = int(request.args.get("skip",  0))

        mistakes = get_mistakes_collection()

        # ── Fetch mistakes sorted by newest first ─────────────
        cursor = mistakes.find(
            {"user_id": ObjectId(user_id)}
        ).sort("timestamp", -1).skip(skip).limit(limit)

        mistake_list = [serialize_mistake(m) for m in cursor]

        # ── Get total count ───────────────────────────────────
        total = mistakes.count_documents(
            {"user_id": ObjectId(user_id)}
        )

        return jsonify({
            "mistakes" : mistake_list,
            "total"    : total,
        }), 200

    except Exception as e:
        print(f"[Mistakes] [ERROR] Get mistakes error: {e}")
        return jsonify({"error": "Could not fetch mistakes."}), 500


# ═════════════════════════════════════════════════════════════
#  ROUTE : GET /mistakes/summary
# ═════════════════════════════════════════════════════════════

@mistakes_bp.route("/summary", methods=["GET"])
@jwt_required()
def get_summary():
    """
    Returns a grouped summary of mistake types for the user.
    Used to show which mistake categories occur most often.

    Response JSON (success 200):
        {
            "summary": [
                {
                    "mistake_type" : "Suboptimal — Used Brute Force",
                    "count"        : 5
                },
                ...
            ],
            "total_problems" : 12,
            "total_mistakes" : 8
        }
    """
    try:
        user_id  = get_jwt_identity()
        mistakes = get_mistakes_collection()

        # ── MongoDB aggregation pipeline ──────────────────────
        pipeline = [
            {
                "$match": {"user_id": ObjectId(user_id)}
            },
            {
                "$group": {
                    "_id"  : "$mistake_type",
                    "count": {"$sum": 1}
                }
            },
            {
                "$sort": {"count": -1}
            }
        ]

        results = list(mistakes.aggregate(pipeline))
        summary = [
            {
                "mistake_type": r["_id"],
                "count"       : r["count"]
            }
            for r in results
        ]

        # ── Get user totals ───────────────────────────────────
        users    = get_users_collection()
        user_doc = users.find_one({"_id": ObjectId(user_id)})

        return jsonify({
            "summary"        : summary,
            "total_problems" : user_doc.get("total_problems", 0),
            "total_mistakes" : user_doc.get("total_mistakes", 0),
        }), 200

    except Exception as e:
        print(f"[Mistakes] [ERROR] Summary error: {e}")
        return jsonify({"error": "Could not fetch summary."}), 500


# ═════════════════════════════════════════════════════════════
#  ROUTE : DELETE /mistakes/clear
# ═════════════════════════════════════════════════════════════

@mistakes_bp.route("/clear", methods=["DELETE"])
@jwt_required()
def clear_mistakes():
    """
    Deletes ALL mistakes for the logged-in user.
    Also resets the user's mistake counter to 0.

    Response JSON (success 200):
        { "message": "All mistakes cleared." }
    """
    try:
        user_id  = get_jwt_identity()
        mistakes = get_mistakes_collection()

        # ── Delete all mistakes for this user ─────────────────
        result = mistakes.delete_many(
            {"user_id": ObjectId(user_id)}
        )

        # ── Reset user counters ───────────────────────────────
        users = get_users_collection()
        users.update_one(
            {"_id": ObjectId(user_id)},
            {"$set": {
                "total_mistakes" : 0,
                "total_problems" : 0,
            }}
        )

        print(f"[Mistakes] Cleared {result.deleted_count} "
              f"mistakes for user {user_id}")

        return jsonify({
            "message": f"All {result.deleted_count} mistakes cleared."
        }), 200

    except Exception as e:
        print(f"[Mistakes] [ERROR] Clear error: {e}")
        return jsonify({"error": "Could not clear mistakes."}), 500


