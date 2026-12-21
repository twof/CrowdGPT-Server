"""Where training is in the dataset."""
from dataclasses import dataclass, field
from typing import Any, Dict


def _start() -> Dict[str, Any]:
    return {"currentChunkIdx": 0, "epoch": 0, "totalSamplesSeen": 0,
            "permutation": [], "permutationPos": 0, "consumed_through_pos": -1}


def _no_shard() -> Dict[str, Any]:
    return {"chunkIdx": 0, "assignedClients": [], "shardId": None,
            "createdAt": None, "round": None, "consumed": False}


def _no_stats() -> Dict[str, Any]:
    return {"totalShardsProcessed": 0, "epochsCompleted": 0, "samplesProcessed": 0, "lastUpdate": None}


@dataclass(eq=False)
class DatasetState:
    """One instance for the life of the server. Its dicts are replaced on load and when an epoch ends,
    so read them from here each time."""
    info: Dict[str, Any] = field(default_factory=dict)             # which chunks exist
    position: Dict[str, Any] = field(default_factory=_start)       # epoch, shuffled order and the next chunk
    current_shard: Dict[str, Any] = field(default_factory=_no_shard)   # the chunk last handed to a pool
    stats: Dict[str, Any] = field(default_factory=_no_stats)
