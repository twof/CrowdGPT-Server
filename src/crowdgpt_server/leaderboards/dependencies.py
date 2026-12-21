"""What the leaderboard routes ask FastAPI for, beyond the shared providers."""
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request


async def get_leaderboard_file(request: Request) -> Path:
    """leaderboard.json, which the status writer refreshes (server.py: update_and_save_status)."""
    return request.app.state.leaderboard_file


LeaderboardFile = Annotated[Path, Depends(get_leaderboard_file)]
