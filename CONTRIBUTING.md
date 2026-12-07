# Contributing to AIRA-NAV

Contributions, bug reports, and reproducibility checks are welcome.

## Development Setup
1. Clone the repository and enter `AIRA-NAV/`:
   ```bash
   pip install -r requirements.txt
   ```
2. Verify the existing test suite passes before making changes:
   ```bash
   pytest tests/ -v
   ```

## Guidelines
- Preserve existing trained checkpoints (`checkpoints/`) and historical benchmark evidence (`results/*.json`).
- Never use ground-truth pedestrian or dynamic obstacle positions inside navigation or safety controllers; all perception must remain sensor-derived (`LidarScan` / `evaluate_from_lidar`).
- Ensure all movement commands in safety-critical modes pass through `PredictiveSafetyShield`.
- Add unit/integration tests in `tests/test_full_system.py` for any bug fix or controller change.
- Run `pytest tests/ -v` before opening a pull request.
