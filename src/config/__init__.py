import importlib
import logging
import os


class Environments:
    LOCAL = "local"
    PRODUCTION = "production"


ENV = os.environ.get("ENV", Environments.LOCAL)


def is_production() -> bool:
    """Check if current environment is production"""
    return ENV == Environments.PRODUCTION


def is_local() -> bool:
    """Check if current environment is local"""
    return ENV == Environments.LOCAL


_logger = logging.getLogger(__name__)

PORT = os.environ.get("PORT", 10000)  # Default port for the application
HOST = "127.0.0.1"

FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY")

REDDIT_CLIENT_ID = os.environ.get("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET = os.environ.get("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT = os.environ.get("REDDIT_USER_AGENT")

# pull in the settings from the correct environment
try:
    mod = importlib.import_module(f"{__name__}.{ENV}_settings")
    for key in dir(mod):
        if key.isupper():
            globals()[key] = mod.__dict__[key]
except ImportError:
    _logger.info(f"Settings file for {ENV} environment not found, using defaults!")


# clean up the exports so that they don't appear in exports
del os
del logging
del importlib
