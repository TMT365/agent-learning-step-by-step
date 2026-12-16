"""Web adapter package.

Note: do not re-export the FastAPI instance as ``src.web.app`` here — that would
shadow the ``src.web.app`` submodule for ``import src.web.app as ...`` users.
Run it with ``uvicorn src.web.app:app`` instead.
"""
from .app import create_app

__all__ = ["create_app"]
