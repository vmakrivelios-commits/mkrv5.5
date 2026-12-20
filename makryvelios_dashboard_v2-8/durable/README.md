# Durable ITA-RW candidate (isolated; no scientific core changes)

**Candidate only.** The pinned core is the exact Resume1 private-access build at commit `af1d9e58bebf0e5f527e18b13fe2a324d3b6c3a7`, core SHA-256 `936d8776f56be56fcf51f584be1f9b355323df14ed4ccb86fd9cf4a97384c20c`. No scientific modules, top-level dependencies, schema, numerical tolerances or approval rules are modified. This nested orchestration entry point is not part of the original engine's core fingerprint; the Git commit separately identifies its transport code. The original engine still verifies the exact pinned runtime, configuration, file hashes, solver receipts and gates on restoration/execution.

## Setup (single owner, separate candidate deployment)

1. Create a **new private** GitHub repository named `makryvelios-research-checkpoints`, initialise with a README. Never use an existing public code repository or add collaborators. The repository stores ciphertext only, but is still confidential.
2. In your GitHub settings create a fine-grained personal access token restricted to that one private repository, with Contents read/write and metadata read. Do not copy the token or encryption key into chat, GitHub source, or any logs. Give it a finite expiration sufficient for your research run. Store the key separately in your own password manager; losing it makes the encrypted archives unrecoverable.
3. Deploy a new separate Streamlit test app from branch `ita-rw-durable-candidate` at `makryvelios_dashboard_v2-8/durable/app.py`. Choose the original Python 3.14 runtime. Pinned dependencies are in this entry point's `requirements.txt`. Restore will fail closed if actual runtime differs from the original checkpoint (including patch-level Python version). No deployment is automatic, and no existing app/repo branch is deleted or overwritten.
4. Configure the following secrets in the candidate app's Streamlit Secrets only (replace the uppercase placeholders locally):

```toml
[research_access]
key = "DISTINCT_OWNER_ACCESS_KEY_64_HEX_CHARACTERS"

[research_checkpoint]
repository = "YOUR_GITHUB_USERNAME/makryvelios-research-checkpoints"
token = "YOUR_REPO_SCOPED_FINE_GRAINED_GITHUB_TOKEN"
encryption_key = "NEW_DISTINCT_RANDOM_64_HEX_CHARACTERS"
```

Generate the two independent 256-bit keys locally (e.g. `openssl rand -hex 32` separately twice); keep the encryption key securely backed up. Do not reuse the app access key as the encryption key. The login gate is the original pinned access module. The token must start with `github_pat_`, not a broad classic token. The code checks repository visibility each save; if it is not private or the name is not the dedicated exact repository name, the runner refuses storage. No checkpoint is transmitted to the public source repo.

5. **Before real data:** verify the new app is locked before supplying the access key, test the private storage with a synthetic/empty fixture in a separate test environment, test reconnect and restore, and verify exact pinned runtime. For the real run, use the actual last trusted Resume1 checkpoint, not a synthetic file. Confirm unattended execution of the recorded exact Gate 3 configuration in the app. No automatic approval of Gate 4+ is possible. The original ITA-PB app and branch remain untouched.

## Failure and recovery semantics

The worker is independent of the browser session while the Streamlit server process survives. It calls the existing engine with `slice_size=1`, immediately saves an encrypted, deduplicated incremental checkpoint, then waits for storage acknowledgement before the next solve. The GitHub manifest pointer is published last with compare-and-swap. Conflicts, storage failure, approval changes, invalid runtime or native failure stop the job. A server crash before the current commit may require replay/recomputation of one not-yet-durably-saved solve. A process restart requires reopening the app and pressing Resume; Streamlit Community Cloud does not guarantee uninterrupted background execution, storage, or capacity. Do not run two deployments against the same checkpoint repository. The native engine remains the sole source of scientific results. The classic Gates 0–6 pipeline inside the candidate can restore the Gate 4 archive after completion; Gate 4+ retains the original manual approval/export procedure.

The repository stores HMAC-named chunks with authenticated AES-GCM encryption. The current manifest is encrypted and integrity-checked; the native engine additionally verifies its complete archive. A new repository is used because the source repository is public. GitHub API rate, storage, and platform quotas still apply. The private repo should not be made public. If a local result exists but is not durably saved, the job is blocked and offers a private recovery archive; do not overwrite or drop that state. It is not safe to silently replace a saved run with an older uploaded one.

## Local verification performed

`python -m unittest -v test_durable.py` (11 synthetic transport/worker tests; in-memory GitHub simulation; not live network/Streamlit).
`python -m unittest discover -s tests -p test_rw_resume_unit.py -v` (six original native synthetic tests). All passed in the preparation workspace. The exact core fingerprint and the original private checkpoint's ZIP and 59 manifest file hashes were checked locally; 31 saved solver receipts reported optimal status and zero gap. No real research solver was executed in the preparation workspace, and no private data has been sent to GitHub. Live private storage, deployment, full environment compatibility, and actual continuation are pending owner configuration and acceptance tests.
