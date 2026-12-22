"""Runs the server's aggregation step on whatever a test has put in the server module."""
from dataclasses import replace


def aggregate(server, ready_pools):
    replace(
        server.AGGREGATION, model=server.MODEL, model_size=server.MODEL_SIZE, config=server.MODEL_CONFIG,
        engram_buckets=server.ENG_NUM_BUCKETS, fl_config=server.FL_CONFIG, cross_check=server.CROSS_CHECK, harden=server.HARDEN,
        momentum=server.MOMENTUM, budget=server.BUDGET, anchor=server.ANCHOR, checkpoints=server.CHECKPOINTS, average=server.AVERAGE,
        online=server.CROWDGPT_AGG_MODE == "online", step_tokens=server.ONLINE_STEP_TOKENS, mem_guard=lambda *_args: True,
    ).run(ready_pools)
