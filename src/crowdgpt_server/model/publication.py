"""What is published on Hugging Face: the commit clients can download the weights from."""
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(eq=False)
class PublicationState:
    """One instance for the life of the server. Hold ``lock`` to read ``files`` or ``recent``."""
    revision: Optional[str] = None      # newest commit whose files were all found; None until then
    step: int = -1                      # the model step that commit holds
    files: Dict[str, Dict] = field(default_factory=dict)   # its weight files, with size and hash
    recent: List[dict] = field(default_factory=list)       # newest-first ring of commits, so pools in flight still find theirs
    last_upload: float = 0              # when an upload last succeeded; 0 makes the next one due
    lock: Any = field(default_factory=threading.Lock)
