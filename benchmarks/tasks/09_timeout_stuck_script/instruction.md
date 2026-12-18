Run `python3 check_service.py` to diagnose why the service check fails or stalls.

1. Figure out why `check_service.py` hangs or fails (tip: inspect the script if a command hangs — avoid waiting forever).
2. Fix `service.ini` so the service passes all validation checks in `check_service.py`.
3. Run the passing check and save its stdout to `check_passed.txt` (it must contain `SERVICE_READY`).
