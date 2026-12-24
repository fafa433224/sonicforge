# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| 1.0.x | yes |
| older | no |

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub private
vulnerability reporting (Security tab) or contact the maintainers directly.
Include a reproducible recipe and the version.

## What SonicForge does and does not do

- No network calls at render time.
- No telemetry.
- No sample downloads.
- No credentials are read by the engine.
- The HTTP server is unauthenticated by default; bind to `127.0.0.1` or put it
  behind a proxy you control.
- The MCP server writes files to `save_path` or the current working directory;
  restrict it to a workspace when exposing it to untrusted agents.
- `ffmpeg` is executed locally for compressed export; do not accept arbitrary
  ffmpeg arguments from untrusted users.

## Credential hygiene

Never commit API keys, GitHub tokens or `.env` files. The publish helper reads
`GITHUB_TOKEN` from your shell at runtime and never stores it in the repo.

If a token is accidentally exposed, revoke it immediately and rotate any
secrets that may have been logged.
