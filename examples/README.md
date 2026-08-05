# Examples

Helper scripts for batch experiments (optional).

| Script | Purpose |
|--------|---------|
| `run-test.ps1` | Sweep years × lower/upper/spacing (Windows PowerShell) |
| `test-spacing.ps1` | Quick spacing / size comparisons |

Run from the **repo root** so imports and data paths resolve:

```powershell
pwsh -File examples/run-test.ps1
```

Adjust `--data_dir` inside the scripts if your data lives under `data/ETHUSDT_1m/extracted`.
