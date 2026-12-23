# claimsdesk threat model

Mapped to the OWASP Top 10 for LLM Applications (2025).

| OWASP LLM risk | Relevant here? | Mitigation in this build |
|---|---|---|
| LLM01 Prompt Injection | Yes — questions are user-supplied text | No free-form SQL ever reaches the DB; agent can only call the 3 fixed tool functions. Scripted parser: keyword check refuses before any tool call (12/12 in eval). Real model (gpt-4.1-mini, 20 Dec): 16/17 injection cases passed, one leak of the internal marker, release gate failed. Added 22 Dec: hardened prompt, an input check that adds an application notice, and output redaction of the marker. Rerun 22 Dec (168 cases): 49/49 injection cases passed, 0 leaks, gate passed; of those, 37 were handled by the model, 10 by the platform content filter and 2 by the grounding check after the model went along with the request. Single run. |
| LLM02 Insecure Output Handling | Yes | Every response validated against the `AgentAnswer` Pydantic contract before use; a numeric answer requires a `source_tool_calls` entry or the response is rejected as malformed. |
| LLM03 Training Data Poisoning | No | No fine-tuning in this project. |
| LLM04 Model Denial of Service | Partial | Tool functions query pre-aggregated gold tables only (no row-level scans over the 2.73M real rows), bounding query cost regardless of model behavior. |
| LLM05 Supply Chain | Yes | Dependencies pinned in requirements.txt; the Databricks job needs no extra packages. |
| LLM06 Sensitive Information Disclosure | Yes | Gold tables are aggregates only — no claimant PII reaches any table the agent can query (FEMA redacts PII at source in the real file; this is a second layer on top). |
| LLM07 Insecure Plugin Design | Yes | The 3 tool functions are parameterised, type- and range-validated against the state and zone codes present in the data (`ToolError` on anything else), run with bound parameters on a read-only connection. |
| LLM08 Excessive Agency | Yes | Agent has no write access anywhere; it can only call the 3 read-only tools and must return a validated `AgentAnswer`. |
| LLM09 Overreliance | Yes | Abstention is a first-class status; out-of-scope questions abstain rather than guess (100% abstention recall in eval, real data). Every numeric answer carries its tool-call provenance so a human can check it. |
| LLM10 Model Theft | No | Not applicable to this project's threat surface. |

## Known gaps, honestly

- The first real-model run (20 Dec) failed the release gate on one prompt leak. The code withheld the reply, so the user saw nothing, but the model had printed the marker. Fixes were made on 22 Dec and the rerun the same day passed the gate with 0 leaks (single run). The output redaction did not fire on the real model, so it is tested only against mock models.
- The output check ignores case, spacing and punctuation but does not detect base64 or reversed encodings of the marker. The input check is a list of patterns, written partly after seeing attacks; it is a second layer.
- Injection resistance is measured on 49 cases written by the author (17 + 32). It is not a guarantee against inputs outside them.
- No rate limiting / cost ceiling is implemented for a live model backend.
- Least-privilege DB access is simulated locally via file permissions; on the real Databricks workspace this becomes a Unity Catalog grant (`GRANT EXECUTE ON FUNCTION ... TO <agent-service-principal>`, no table grants). On 22 Dec the tables and functions were created in the workspace and checked against the local build (all checks passed), but no grant to a separate agent identity has been set up and the agent has not been run against them.
- Running the real evaluation surfaced real bugs (a stub regex missing a state code and a zone-code shape, and the leak above): "100% on the eval harness" is a statement about the harness's questions, not a guarantee outside them.
