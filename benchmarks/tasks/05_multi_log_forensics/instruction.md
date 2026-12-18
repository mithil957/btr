Investigate the log files in `logs/` (`deploy.log`, `gateway.log`, `worker.log`) to diagnose a production outage:

1. Find the `request_id` associated with the `ERR_POOL_EXHAUSTED` fatal error in `worker.log`.
2. Correlate that `request_id` in `gateway.log` to identify the HTTP `endpoint` and the `deploy_tag` active when it failed.
3. Correlate that `deploy_tag` in `deploy.log` to identify the exact `commit_sha`.
4. Count the total number of `status=503` lines in `gateway.log`.

Write `diagnosis.json` with exact keys:
```json
{
  "request_id": "...",
  "endpoint": "...",
  "deploy_tag": "...",
  "commit_sha": "...",
  "status_503_count": 0
}
```
