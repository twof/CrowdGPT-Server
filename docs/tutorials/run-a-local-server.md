# Run a local server and watch a pool form

In this tutorial you start the coordinator on your own machine, play two volunteer clients with
`curl`, and watch the server pair them into a pool and hand them the same task. It takes about 20
minutes. No GPU and no Hugging Face account are needed.

You need:

- Linux or macOS with Python 3.11 or 3.12, `git` and `curl`;
- about 8 GB of free RAM (the server holds the model in memory);
- about 15 GB of free disk.

## 1. Install

```bash
git clone https://github.com/Vxtzq/CrowdGPT-Server.git
cd CrowdGPT-Server
python3 -m venv .venv
. .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

The last command installs the `crowdgpt-server` command.

## 2. Start the server in its own directory

The server keeps its model, accounts and database in a state directory. Give it an empty one, so
this tutorial cannot touch anything else:

```bash
mkdir -p ~/crowdgpt-tutorial
export CROWDGPT_HOME=~/crowdgpt-tutorial
export CROWDGPT_ADMIN_SECRET=dev-secret
crowdgpt-server
```

The server prints a report on the (missing) checkpoints, builds a fresh model and starts
listening. Wait for this line:

```
INFO:     Uvicorn running on http://0.0.0.0:5006 (Press CTRL+C to quit)
```

Leave it running and open a second terminal for the next steps.

## 3. Check that it answers

```bash
curl -s localhost:5006/health
```

```json
{"status":"ok","version":"3.4","round":1,"aggregating":false,"uptimeSeconds":13.2,"modelSize":657787392}
```

The server is in round 1, at step 0, with a model of 658 M parameters.

## 4. Create an account for the first volunteer

```bash
curl -s -X POST localhost:5006/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"alice","email":"alice@example.com","password":"correct-horse"}'
```

```json
{"token":"hNvdkjQRaQ6R1bqWRACUIQDzHNw9yZ4J61YSW0Uh4YI","uuid":"59dc5949-...","username":"alice"}
```

Copy the token into a variable. Then describe a GPU the way the real client does, with
`X-Client-*` headers:

```bash
TOKEN=<the token you got>
HW="-H X-Client-Version:4.36 -H X-Client-Backend:cuda -H X-Client-Autocast:bf16 \
    -H X-Client-Optim:adamw_fp32 -H X-Client-Gpu-Name:RTX4090 -H X-Client-Vram-Gb:24 \
    -H X-Client-Tokens-Per-Sec:5000"
```

## 5. Ask for work as Alice

```bash
curl -s -i "localhost:5006/fl/task?skip_weights=true" -H "Authorization: Bearer $TOKEN" $HW
```

```
HTTP/1.1 200 OK
x-status: wait
x-pool-id: p1797808281438_0d83f1
x-pool-fill: 1

{"status": "wait", "message": "Matching pool (1/2)", "poolId": "p1797808281438_0d83f1", "poolFill": 1, "poolSize": 2}
```

There was no pool to join, so the server created one with Alice in it and told her to wait. A pool
needs two members, because the server only trusts a delta that another volunteer reproduces.
`skip_weights=true` asks for the task without the 1.3 GB of weights.

## 6. Arrive as a second volunteer

A pool never holds two clients from the same IP address. Both of your clients are on
`127.0.0.1`, so the second one has to come from a different address. The server trusts
`X-Forwarded-For` from localhost (that is how a reverse proxy passes on the real client's address),
so you can use it to play a second volunteer at `10.0.0.2`. This one stays anonymous:

```bash
curl -s -i "localhost:5006/fl/task?skip_weights=true" -H "X-Forwarded-For: 10.0.0.2" $HW
```

```
HTTP/1.1 200 OK
x-task-id: round_1_p1797808281438_0d83f1
x-pool-id: p1797808281438_0d83f1

{"taskId":"round_1_p1797808281438_0d83f1","globalStep":0,"currentRound":1, ...
 "datasetConfig":{"repoId":"Vxtzq/CrowdGPT","chunkIdx":5151,"totalChunks":5659, ...
```

The second client was compatible with Alice's pool (same backend, precision and GPU generation), so
it joined. That filled the pool, and the server activated it:

- it picked a data chunk,
- it fixed the number of steps, the precision and the optimizer,
- it returned a task.

## 7. Ask again as Alice

```bash
curl -s "localhost:5006/fl/task?skip_weights=true" -H "Authorization: Bearer $TOKEN" $HW \
  | python3 -m json.tool | grep -E '"taskId"|"chunkIdx"|"targetLocalSteps"|"slot"|"source"'
```

```
    "taskId": "round_1_p1797808281438_0d83f1",
        "chunkIdx": 5151,
        "slot": 0,
        "targetLocalSteps": 1500,
        "source": "coordinator",
```

Alice now gets **the same task**: the same chunk, the same 1500 steps, and the same seed and
optimizer if you look further. She has slot 0 and the second client slot 1. Because both train
identically, the server can later compare their deltas.

`"source": "coordinator"` means the weights would be streamed by this server. A server that
publishes to Hugging Face points clients at a published revision instead.

## 8. Send a heartbeat

While training, the client tells the server it is still alive:

```bash
curl -s "localhost:5006/fl/heartbeat?taskId=round_1_p1797808281438_0d83f1" -H "Authorization: Bearer $TOKEN"
```

```json
{"status": "ok", "task": "active"}
```

A client that stays silent for 15 minutes is dropped from its pool.

## 9. Look at it as the operator

Operator routes need the admin secret you exported in step 2:

```bash
curl -s -o /dev/null -w "%{http_code}\n" localhost:5006/api/admin/clients
curl -s localhost:5006/api/admin/clients -H "X-Admin-Secret: dev-secret" | python3 -m json.tool | head -30
```

The first call prints `403`. The second lists both clients with the hardware the server derived
from their headers (`"arch": "ada"`, `"card": "4090"`) and the pool they are in, now `training`.

The public view needs no secret:

```bash
curl -s "localhost:5006/api/public_log?limit=5"
```

It shows `server_start` and a `pool_start` event with the chunk, steps and precision of your pool.

## 10. Let one volunteer give up

```bash
curl -s -X POST "localhost:5006/fl/task/release?taskId=round_1_p1797808281438_0d83f1" \
  -H "X-Forwarded-For: 10.0.0.2"
curl -s "localhost:5006/api/public_log?limit=1"
```

```json
{"status":"ok","released":true}
... "type": "pool_rescue", "pool": "p1797808281438_0d83f1", "state": "opened", "reason": "released"
```

The second client left. Alice alone could not be verified, so the server opened a *rescue seat*:
the next compatible client that asks for work will get the second client's place and the same
task.

## 11. Stop the server

Press `Ctrl+C` in the first terminal. The server saves the model before exiting (a few seconds).
Then look at what it left behind:

```bash
ls ~/crowdgpt-tutorial
```

```
checkpoints  data  leaderboard.json  loss_history.json  orchestrator_node_key.pem
orchestrator_object_secret  orchestrator_state.sqlite3  pending_uploads  public_events.jsonl
public_log.json  public_log_salt.txt  server.log  status.json  users.json  work_tmp
```

Start it again with the same `CROWDGPT_HOME` and Alice's pool is still there, restored from
`orchestrator_state.sqlite3`. Delete the directory when you are done.

## What you have seen

- A client is recognised by its account, or by its IP address when anonymous.
- `/fl/task` puts compatible clients into a pool and answers `wait` until the pool is full.
- A full pool gets one task, identical for every member, so their results can be compared.
- Heartbeats keep a member in its pool. A member that leaves opens a rescue seat.
- State lives in the directory given by `CROWDGPT_HOME`.

Next:

- [What the server is responsible for](../explanations/server-responsibilities.md) follows the task
  through upload, verification and aggregation.
- [Deploy](../how-to/deploy.md) runs a real server.
