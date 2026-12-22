# CrowdGPT server documentation

This documentation follows the [Diátaxis](https://diataxis.fr/) framework. Each page has one
purpose, and its folder tells you which:

| | For learning | For working |
|---|---|---|
| **Practical** | [Tutorials](#tutorials): lessons you follow from start to finish | [How-to guides](#how-to-guides): steps to reach one goal |
| **Theoretical** | [Explanations](#explanations): why the server works the way it does | [Reference](#reference): exact facts to look up |

New here? Do the tutorial, then read
[What the server is responsible for](explanations/server-responsibilities.md).

## Tutorials

- [Run a local server and watch a pool form](tutorials/run-a-local-server.md): start the server,
  play two volunteers with `curl`, and see them paired into a pool and given the same task.

## How-to guides

- [Deploy a server](how-to/deploy.md): Docker or systemd, upgrades, reverse proxy, password
  recovery, admin access, backups.
- [Operate a running server](how-to/operate-a-server.md): end a round, require a client version,
  ban users, roll back the model, publish now.

## Reference

- [HTTP API](reference/http-api.md): every route, its authentication and parameters.
- [Client protocol](reference/client-protocol.md): `/fl/task` headers and answers, the task
  payload, the upload format and its status codes.
- [Configuration](reference/configuration.md): every environment variable and constant.
- [State and files](reference/state-and-files.md): what is written where, and the SQLite schema.
- [Modules](reference/modules.md): the package's modules, the sections of `server.py`, scripts.

## Explanations

- [What the server is responsible for](explanations/server-responsibilities.md): the overview, with
  the end-to-end diagrams. Start here.
- [Matchmaking and pools](explanations/matchmaking-and-pools.md): why pools, compatibility, and the
  life of a pool.
- [Verification and aggregation](explanations/verification-and-aggregation.md): from an upload to a
  new global model.
- [Durability and the audit trail](explanations/durability-and-audit.md): memory, files and SQLite;
  restarts; signed round records.
- [Security model](explanations/security-model.md): identities, trust, defences, privacy.
- [Known gaps](explanations/known-gaps.md): where the code differs from what its names and docs
  suggest (version 3.4).

Design notes and proposals, kept for their reasoning (older notes start with what has changed since):

- [Server package partition proposal (SD-001)](explanations/package-partition-proposal.md) (proposed)
- [Sparse deltas](explanations/sparse-deltas.md)
- [Orchestrator core](explanations/orchestrator-core.md)
- [Pool overflow proposal](explanations/pool-overflow-proposal.md) (superseded)

## Writing new pages

- Put a page in exactly one folder. A page that both teaches and lists options should become two
  pages that link to each other.
- Tutorials use commands that were run and outputs that were seen.
- Reference pages describe what the code does, not what it should do. Put the "why" in an
  explanation and the discrepancies in [Known gaps](explanations/known-gaps.md).
- Cite code by function or section name rather than line number; `server.py` is being split.
