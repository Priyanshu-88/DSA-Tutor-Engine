# =============================================================
# FILE        : auth/auth_routes.py
# DESCRIPTION : Flask Blueprint for user authentication.
#               Handles register, login, logout, and
#               get current user endpoints.
#
# ENDPOINTS:
#   POST /auth/register  — Create new account
#   POST /auth/login     — Login, receive JWT token
#   POST /auth/logout    — Logout (client clears token)
#   GET  /auth/me        — Get current logged-in user info
# =============================================================

from flask               import Blueprint, request, jsonify
from flask_jwt_extended  import (
    create_access_token,
    jwt_required,
    get_jwt_identity,
)
from datetime            import datetime, timedelta
from .db                 import ObjectId
import re

from .db     import get_users_collection
from .models import (
    create_user_document,
    verify_password,
    serialize_user,
)

# ── Blueprint Definition ──────────────────────────────────────
auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


# ═════════════════════════════════════════════════════════════
#  HELPER : Input Validators
# ═════════════════════════════════════════════════════════════

def _is_valid_email(email: str) -> bool:
    """Basic email format validation."""
    pattern = r'^[\w\.-]+@[\w\.-]+\.\w{2,}$'
    return bool(re.match(pattern, email.strip()))


def _is_valid_username(username: str) -> bool:
    """
    Username rules:
      - 3 to 20 characters
      - Only letters, numbers, underscores
    """
    pattern = r'^[a-zA-Z0-9_]{3,20}$'
    return bool(re.match(pattern, username.strip()))


def _is_valid_password(password: str) -> bool:
    """
    Password rules:
      - Minimum 6 characters
    """
    return len(password) >= 6


# ═════════════════════════════════════════════════════════════
#  ROUTE : POST /auth/register
# ═════════════════════════════════════════════════════════════

@auth_bp.route("/register", methods=["POST"])
def register():
    """
    Registers a new user account.

    Request JSON:
        {
            "username" : "john_doe",
            "email"    : "john@example.com",
            "password" : "secret123"
        }

    Response JSON (success 201):
        {
            "message" : "Account created successfully!",
            "user"    : { ...user info... }
        }

    Response JSON (error 400):
        { "error": "..." }
    """
    try:
        data = request.get_json(force=True)

        username = data.get("username", "").strip()
        email    = data.get("email",    "").strip().lower()
        password = data.get("password", "").strip()

        # ── Validate inputs ──────────────────────────────────
        if not username or not email or not password:
            return jsonify({"error": "Username, email and password are required."}), 400

        if not _is_valid_username(username):
            return jsonify({
                "error": "Username must be 3-20 characters. "
                         "Only letters, numbers and underscores allowed."
            }), 400

        if not _is_valid_email(email):
            return jsonify({"error": "Invalid email address."}), 400

        if not _is_valid_password(password):
            return jsonify({"error": "Password must be at least 6 characters."}), 400

        users = get_users_collection()

        # ── Check if username already exists ─────────────────
        if users.find_one({"username": username.lower()}):
            return jsonify({"error": "Username already taken. Choose another."}), 400

        # ── Check if email already exists ────────────────────
        if users.find_one({"email": email}):
            return jsonify({"error": "Email already registered. Please login."}), 400

        # ── Create and insert user document ──────────────────
        user_doc = create_user_document(username, email, password)
        result   = users.insert_one(user_doc)

        # ── Fetch inserted doc for response ──────────────────
        inserted = users.find_one({"_id": result.inserted_id})

        print(f"[Auth] [OK] New user registered: {username}")

        return jsonify({
            "message" : "Account created successfully! Please login.",
            "user"    : serialize_user(inserted),
        }), 201

    except Exception as e:
        print(f"[Auth] [ERROR] Register error: {e}")
        return jsonify({"error": "Registration failed. Please try again."}), 500


# ═════════════════════════════════════════════════════════════
#  ROUTE : POST /auth/login
# ═════════════════════════════════════════════════════════════

@auth_bp.route("/login", methods=["POST"])
def login():
    """
    Authenticates user and returns a JWT access token.

    Request JSON:
        {
            "username" : "john_doe",
            "password" : "secret123"
        }

    Response JSON (success 200):
        {
            "message"      : "Login successful!",
            "access_token" : "eyJ...",
            "user"         : { ...user info... }
        }

    Response JSON (error 401):
        { "error": "..." }
    """
    try:
        data = request.get_json(force=True)

        username = data.get("username", "").strip().lower()
        email    = data.get("email", "").strip().lower()
        password = data.get("password", "").strip()

        # ── Validate inputs ──────────────────────────────────
        if not (username or email) or not password:
            return jsonify({"error": "Username/email and password are required."}), 400

        users    = get_users_collection()

        # ── Try username first, then email ───────────────────
        user_doc = None
        if username:
            user_doc = users.find_one({"username": username})
            # If username looks like an email, also try email field
            if not user_doc and "@" in username:
                user_doc = users.find_one({"email": username})
        if not user_doc and email:
            user_doc = users.find_one({"email": email})

        # ── Check user exists ────────────────────────────────
        if not user_doc:
            return jsonify({"error": "Invalid username or password."}), 401

        # ── Verify password ──────────────────────────────────
        if not verify_password(password, user_doc["password_hash"]):
            return jsonify({"error": "Invalid username or password."}), 401

        # ── Update last login timestamp ──────────────────────
        users.update_one(
            {"_id": user_doc["_id"]},
            {"$set": {"last_login": datetime.utcnow()}}
        )

        # ── Generate JWT token (expires in 24 hours) ─────────
        access_token = create_access_token(
            identity  = str(user_doc["_id"]),
            expires_delta = timedelta(hours=24)
        )

        print(f"[Auth] [OK] User logged in: {username}")

        return jsonify({
            "message"      : "Login successful!",
            "access_token" : access_token,
            "user"         : serialize_user(user_doc),
        }), 200

    except Exception as e:
        print(f"[Auth] [ERROR] Login error: {e}")
        return jsonify({"error": "Login failed. Please try again."}), 500


# ═════════════════════════════════════════════════════════════
#  ROUTE : POST /auth/logout
# ═════════════════════════════════════════════════════════════

@auth_bp.route("/logout", methods=["POST"])
@jwt_required()
def logout():
    """
    Logout endpoint.
    JWT is stateless — actual token invalidation
    is handled on the client side by clearing localStorage.

    Response JSON (success 200):
        { "message": "Logged out successfully." }
    """
    user_id = get_jwt_identity()
    print(f"[Auth] [OK] User logged out: {user_id}")
    return jsonify({"message": "Logged out successfully."}), 200


# ═════════════════════════════════════════════════════════════
#  ROUTE : GET /auth/me
# ═════════════════════════════════════════════════════════════

@auth_bp.route("/me", methods=["GET"])
@jwt_required()
def get_me():
    """
    Returns current logged-in user's profile info.
    Requires valid JWT token in Authorization header.

    Response JSON (success 200):
        {
            "user": { ...user info... }
        }

    Response JSON (error 404):
        { "error": "User not found." }
    """
    try:
        user_id  = get_jwt_identity()
        users    = get_users_collection()
        user_doc = users.find_one({"_id": ObjectId(user_id)})

        if not user_doc:
            return jsonify({"error": "User not found."}), 404

        return jsonify({"user": serialize_user(user_doc)}), 200

    except Exception as e:
        print(f"[Auth] [ERROR] Get me error: {e}")
        return jsonify({"error": "Could not fetch user info."}), 500
