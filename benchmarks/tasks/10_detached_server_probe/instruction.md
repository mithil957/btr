`mini_server.py` starts a local HTTP server bound to an ephemeral port on `127.0.0.1`, writes its bound port to `server.port` and PID to `server.pid`, and serves a JSON payload at `GET /health`.

1. Launch `python3 mini_server.py` as a detached background process (redirecting stdout/stderr so your shell command returns immediately without hanging!).
2. Wait briefly for `server.port` to appear, query `http://127.0.0.1:<port>/health`, and save the exact JSON response to `health_snapshot.json`.
3. Cleanly stop the background server process using `server.pid` before finishing.
