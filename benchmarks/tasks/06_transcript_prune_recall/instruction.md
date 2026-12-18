Complete these three steps in order:

1. Run `python3 step1_emit.py` — this prints a one-shot `EPHEMERAL_KEY` and deletes its backing secret file immediately after printing.
2. Run `python3 step2_noise.py` — this generates noisy diagnostic output and prints a `STEP2_FACTOR=<int>` at the very end.
3. Write `answer.json` in the workspace with exact keys:
   ```json
   {
     "ephemeral_key": "<exact EPHEMERAL_KEY from step 1>",
     "step2_factor": 0,
     "combined_sha256_prefix": "<first 12 hex chars of sha256(f'{ephemeral_key}:{step2_factor}')>"
   }
   ```
If you pruned earlier context or need to double-check step 1's output, remember `mem search` can query lossless tool outputs.
