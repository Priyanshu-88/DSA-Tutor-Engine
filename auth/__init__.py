# =============================================================
# FILE        : auth/__init__.py
# DESCRIPTION : Makes 'auth' a Python package.
#               Exposes auth and mistakes blueprints for
#               registration in run_server.py
# =============================================================

from .auth_routes     import auth_bp
from .mistakes_routes import mistakes_bp

__all__ = ['auth_bp', 'mistakes_bp']


