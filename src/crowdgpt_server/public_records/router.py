"""Public records: the signed round audit trail, the node registry, the public event log and the loss
history. Read-only, no secret needed, no private data."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from crowdgpt_server.dependencies import Nodes, Orch, Pub

router = APIRouter()


@router.get("/audit")
def audit_page():
    return HTMLResponse("""<!doctype html><html><head><meta charset="utf-8">
<title>CrowdGPT audit</title><style>body{font:14px system-ui;max-width:1100px;margin:2rem auto}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:.35rem;text-align:left}
code{font-size:12px}</style></head><body>
<h1>CrowdGPT audit</h1><p>Append-only signed round records. Reported, checked and held-out values are never merged.</p>
<p id="chain"></p><table><thead><tr><th>round</th><th>leader</th><th>record hash</th><th>weights</th><th>bytes</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
async function main(){
 const r=await fetch('/api/audit/rounds').then(x=>x.json());
 const c=await fetch('/api/audit/chain').then(x=>x.json());
 document.getElementById('chain').textContent=`chain ok=${c.ok} rounds=${c.rounds} broken=${JSON.stringify(c.broken)}`;
 const tb=document.getElementById('rows');
 for(const item of r.rounds){
  const rec=item.record, tr=document.createElement('tr');
  tr.innerHTML=`<td>${rec.round}</td><td><code>${rec.leader}</code></td>`+
   `<td><code>${(rec.certificate&&rec.certificate[0]?rec.certificate[0].sig:'').slice(0,16)}…</code></td>`+
   `<td><code>${rec.aggregate_weights.slice(0,16)}…</code></td>`+
   `<td>${rec.bytes.down}/${rec.bytes.up}</td>`;
  tb.appendChild(tr);
 }
}
main();
</script></body></html>""", media_type="text/html")

@router.get("/api/audit/rounds")
def audit_rounds(orch: Orch):
    if orch is None: return {"rounds": []}
    return {"rounds": orch.audit.rounds()}

@router.get("/api/audit/checkpoint")
def audit_checkpoint(orch: Orch, upto: int | None = None):
    if orch is None: raise HTTPException(404, "Orchestrator state disabled")
    return orch.audit.checkpoint(upto)

@router.get("/api/audit/proof")
def audit_proof(orch: Orch, round: int):
    if orch is None: raise HTTPException(404, "Orchestrator state disabled")
    try: return orch.audit.inclusion(round)
    except KeyError: raise HTTPException(404, f"round {round} not published")

@router.get("/api/audit/chain")
def audit_chain(orch: Orch):
    if orch is None: return {"rounds": 0, "broken": [], "ok": True}
    return orch.audit.verify_chain()

@router.get("/api/node")
def get_node(orch: Orch, nodes: Nodes):
    if orch is None: raise HTTPException(404, "Orchestrator state disabled")
    return {"nodes": [n.record for n in nodes.active()]}

@router.get("/api/nodes")
def get_nodes(orch: Orch, nodes: Nodes):
    return get_node(orch, nodes)

# ── public log (no secret needed, no private data inside) ──
@router.get("/api/public_log")
def api_public_log(pub: Pub, limit: int = 200, type: str = "", since: int = 0):
    return {"events": pub.tail(limit, type, since)}

@router.get("/api/loss_history")
def api_loss_history(pub: Pub, rounds: int = 2000, pools: int = 2000):
    with pub._lock:
        r = list(pub.rounds)[-max(1, min(rounds, 20000)):]
        p = list(pub.pools)[-max(1, min(pools, 2000)):]
    return {"rounds": r, "pools": p, "note": "loss = token-weighted client-reported training loss of cross-checked deltas; "
            "heldoutLoss (when present) is the server-side evaluator's loss"}
