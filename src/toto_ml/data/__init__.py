"""Data persistence and automated synchronization for TOTO draws."""

from .storage import TotoDatabase, DrawRecord, PrizeTierRecord
from .sync import sync_all, seed_from_github_archive, sync_from_singapore_pools

__all__ = [
    "TotoDatabase",
    "DrawRecord",
    "PrizeTierRecord",
    "sync_all",
    "seed_from_github_archive",
    "sync_from_singapore_pools",
]
