# =============================================================
# FILE        : auth/db.py
# DESCRIPTION : SQLite database module (replaces MongoDB).
#               Provides the same API surface so auth_routes.py
#               and mistakes_routes.py work without changes.
# DATABASE    : dsa_llm_engine.db  (auto-created)
# TABLES      : users, mistakes
# =============================================================

import sqlite3
import os
import json
import uuid
from datetime import datetime

# ── Database path ─────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(ROOT, "dsa_llm_engine.db")

# ── Global connection ─────────────────────────────────────────
_conn = None


# ═════════════════════════════════════════════════════════════
#  SQLITE DICT WRAPPER  —  Makes rows behave like MongoDB docs
# ═════════════════════════════════════════════════════════════

class ObjectId(str):
    """Minimal ObjectId replacement — just a string UUID."""
    def __new__(cls, value=None):
        if value is None:
            value = uuid.uuid4().hex
        return super().__new__(cls, value)

    def __repr__(self):
        return f"ObjectId('{self}')"


class SQLiteCollection:
    """
    Wraps a SQLite table to provide a MongoDB-like API.
    Supports: insert_one, find_one, find, update_one,
              delete_many, count_documents, aggregate.
    """

    def __init__(self, conn, table_name):
        self.conn  = conn
        self.table = table_name

    # ── INSERT ────────────────────────────────────────────────
    def insert_one(self, doc: dict):
        doc = dict(doc)  # copy
        if "_id" not in doc:
            doc["_id"] = ObjectId()
        else:
            doc["_id"] = str(doc["_id"])

        # Serialize datetime and bytes
        for k, v in doc.items():
            if isinstance(v, datetime):
                doc[k] = v.isoformat()
            elif isinstance(v, bytes):
                doc[k] = v.decode("utf-8", errors="replace")

        columns = ", ".join(doc.keys())
        placeholders = ", ".join(["?"] * len(doc))
        values = list(doc.values())

        cur = self.conn.cursor()
        cur.execute(
            f"INSERT INTO {self.table} ({columns}) VALUES ({placeholders})",
            values,
        )
        self.conn.commit()

        class InsertResult:
            def __init__(self, inserted_id):
                self.inserted_id = inserted_id

        return InsertResult(doc["_id"])

    # ── FIND ONE ──────────────────────────────────────────────
    def find_one(self, query: dict):
        where, params = self._build_where(query)
        cur = self.conn.cursor()
        cur.execute(f"SELECT * FROM {self.table} WHERE {where} LIMIT 1", params)
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_doc(row, cur.description)

    # ── FIND (returns list-like cursor) ───────────────────────
    def find(self, query: dict):
        where, params = self._build_where(query)
        return SQLiteCursor(self.conn, self.table, where, params)

    # ── UPDATE ONE ────────────────────────────────────────────
    def update_one(self, query: dict, update: dict):
        set_parts  = []
        set_params = []
        inc_parts  = []
        inc_params = []

        if "$set" in update:
            for k, v in update["$set"].items():
                if isinstance(v, datetime):
                    v = v.isoformat()
                set_parts.append(f"{k} = ?")
                set_params.append(v)

        if "$inc" in update:
            for k, v in update["$inc"].items():
                inc_parts.append(f"{k} = COALESCE({k}, 0) + ?")
                inc_params.append(v)

        all_parts  = set_parts + inc_parts
        all_params = set_params + inc_params

        if not all_parts:
            return

        where, where_params = self._build_where(query)
        sql = f"UPDATE {self.table} SET {', '.join(all_parts)} WHERE {where}"
        self.conn.cursor().execute(sql, all_params + where_params)
        self.conn.commit()

    # ── DELETE MANY ───────────────────────────────────────────
    def delete_many(self, query: dict):
        where, params = self._build_where(query)
        cur = self.conn.cursor()
        cur.execute(f"DELETE FROM {self.table} WHERE {where}", params)
        self.conn.commit()

        class DeleteResult:
            def __init__(self, count):
                self.deleted_count = count

        return DeleteResult(cur.rowcount)

    # ── COUNT DOCUMENTS ───────────────────────────────────────
    def count_documents(self, query: dict):
        where, params = self._build_where(query)
        cur = self.conn.cursor()
        cur.execute(
            f"SELECT COUNT(*) FROM {self.table} WHERE {where}", params
        )
        return cur.fetchone()[0]

    # ── AGGREGATE (minimal — supports $match, $group, $sort) ─
    def aggregate(self, pipeline: list):
        match_q  = {}
        group_by = None
        sort_by  = None

        for stage in pipeline:
            if "$match" in stage:
                match_q = stage["$match"]
            elif "$group" in stage:
                group_by = stage["$group"]
            elif "$sort" in stage:
                sort_by = stage["$sort"]

        where, params = self._build_where(match_q)

        if group_by and "_id" in group_by:
            group_field = group_by["_id"].lstrip("$")
            # Find aggregation fields
            agg_parts = []
            for alias, expr in group_by.items():
                if alias == "_id":
                    continue
                if isinstance(expr, dict) and "$sum" in expr:
                    agg_parts.append(f"COUNT(*) AS {alias}")

            select = f"{group_field} AS _id, {', '.join(agg_parts)}"
            sql = (f"SELECT {select} FROM {self.table} "
                   f"WHERE {where} GROUP BY {group_field}")

            if sort_by:
                for col, direction in sort_by.items():
                    order = "ASC" if direction == 1 else "DESC"
                    sql += f" ORDER BY {col} {order}"

            cur = self.conn.cursor()
            cur.execute(sql, params)
            results = []
            for row in cur.fetchall():
                results.append(self._row_to_doc(row, cur.description))
            return results

        return []

    # ── CREATE INDEX (no-op, SQLite indexes created at init) ──
    def create_index(self, keys, **kwargs):
        pass  # Handled at table creation

    # ── INTERNAL HELPERS ──────────────────────────────────────
    def _build_where(self, query: dict):
        if not query:
            return "1=1", []
        parts  = []
        params = []
        for k, v in query.items():
            parts.append(f"{k} = ?")
            params.append(str(v) if isinstance(v, ObjectId) else v)
        return " AND ".join(parts), params

    def _row_to_doc(self, row, description):
        doc = {}
        for i, col in enumerate(description):
            col_name = col[0]
            val = row[i]
            doc[col_name] = val

        # Convert _id to ObjectId-like string
        if "_id" in doc:
            doc["_id"] = ObjectId(doc["_id"])

        # Convert ISO timestamps back to datetime objects
        for key in ["created_at", "last_login", "timestamp"]:
            if key in doc and doc[key] and isinstance(doc[key], str):
                try:
                    doc[key] = datetime.fromisoformat(doc[key])
                except (ValueError, TypeError):
                    pass

        # Convert password_hash back to bytes for bcrypt
        if "password_hash" in doc and isinstance(doc["password_hash"], str):
            doc["password_hash"] = doc["password_hash"].encode("utf-8")

        return doc


class SQLiteCursor:
    """Chainable cursor that mimics pymongo's cursor API."""

    def __init__(self, conn, table, where, params):
        self.conn   = conn
        self.table  = table
        self.where  = where
        self.params = params
        self._sort  = ""
        self._skip  = 0
        self._limit = -1

    def sort(self, field, direction=-1):
        order = "ASC" if direction == 1 else "DESC"
        self._sort = f" ORDER BY {field} {order}"
        return self

    def skip(self, n):
        self._skip = n
        return self

    def limit(self, n):
        self._limit = n
        return self

    def __iter__(self):
        sql = f"SELECT * FROM {self.table} WHERE {self.where}"
        sql += self._sort
        if self._limit > 0:
            sql += f" LIMIT {self._limit}"
        if self._skip > 0:
            sql += f" OFFSET {self._skip}"

        cur = self.conn.cursor()
        cur.execute(sql, self.params)
        desc = cur.description
        for row in cur.fetchall():
            doc = {}
            for i, col in enumerate(desc):
                doc[col[0]] = row[i]
            if "_id" in doc:
                doc["_id"] = ObjectId(doc["_id"])
            for key in ["created_at", "last_login", "timestamp"]:
                if key in doc and doc[key] and isinstance(doc[key], str):
                    try:
                        doc[key] = datetime.fromisoformat(doc[key])
                    except (ValueError, TypeError):
                        pass
            if "password_hash" in doc and isinstance(doc["password_hash"], str):
                doc["password_hash"] = doc["password_hash"].encode("utf-8")
            yield doc


# ═════════════════════════════════════════════════════════════
#  PUBLIC API  —  Same signatures as the old MongoDB version
# ═════════════════════════════════════════════════════════════

def _init_tables(conn):
    """Create tables if they don't exist."""
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            _id              TEXT PRIMARY KEY,
            username         TEXT UNIQUE NOT NULL,
            email            TEXT UNIQUE NOT NULL,
            password_hash    TEXT NOT NULL,
            created_at       TEXT,
            last_login       TEXT,
            total_problems   INTEGER DEFAULT 0,
            total_mistakes   INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS mistakes (
            _id              TEXT PRIMARY KEY,
            user_id          TEXT NOT NULL,
            problem          TEXT,
            user_approach    TEXT,
            mistake_type     TEXT,
            description      TEXT,
            suggestion       TEXT,
            timestamp        TEXT,
            reviewed         INTEGER DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_mistakes_user
            ON mistakes(user_id);
        CREATE INDEX IF NOT EXISTS idx_mistakes_ts
            ON mistakes(timestamp);
    """)
    conn.commit()


def get_db():
    """
    Returns the database connection.
    Creates tables on first call (lazy init).
    """
    global _conn
    if _conn is not None:
        return _conn

    _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    _init_tables(_conn)
    print(f"[SQLite] [OK] Connected to '{DB_PATH}'")
    return _conn


def get_users_collection():
    """Returns a MongoDB-like collection wrapper for 'users'."""
    return SQLiteCollection(get_db(), "users")


def get_mistakes_collection():
    """Returns a MongoDB-like collection wrapper for 'mistakes'."""
    return SQLiteCollection(get_db(), "mistakes")


def close_db():
    """Closes the SQLite connection gracefully."""
    global _conn
    if _conn:
        _conn.close()
        _conn = None
        print("[SQLite] Connection closed.")
