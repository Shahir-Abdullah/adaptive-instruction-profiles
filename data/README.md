# data/

Raw and processed data are git-ignored (size and licences). Recreate them with:

```bash
python scripts/download_data.py      # -> data/raw/{oulad,uci,assistments}
python experiments/run_all.py        # builds data/processed/ caches on first use
```

| Folder | Contents |
|---|---|
| `raw/oulad/` | 7 OULAD CSV files (CC BY 4.0) |
| `raw/uci/` | `student-por.csv`, `student-mat.csv` (CC BY 4.0) |
| `raw/assistments/` | `skill_builder_data_corrected.csv` (free for research; SHA-256 checked) |
| `processed/` | `vle_daily.parquet` (clicks per student and day), `oulad_w{2,4,6}.csv` (cutoff features) |
