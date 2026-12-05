# Contributing

Issues and PRs in English or Japanese are both welcome. 日本語でのIssue・PRも歓迎です。

* Every quality claim needs a number from `furoshiki kld` or `furoshiki smoke` and the command that produced it.
* Report fidelity **per domain** (ja / code / en). An average alone is not accepted.
* New architectures go in `furoshiki/archs/`, with a test that reproduces a published checkpoint size.
* Do not commit benchmark data, calibration text or weights; link to them.

## Secrets

* Credentials are read **only from environment variables** (e.g. `AWS_BEARER_TOKEN_BEDROCK`); profiles store the
  variable *name*, never a value. Never put keys in YAML, notebooks, reports or commit messages.
* `runs/`, `data/` and `.env*` are git-ignored. Reports record replies and token usage, not request headers.
* This repository has GitHub secret scanning with push protection enabled. If a key is ever pushed, revoke it first,
  then clean history.
