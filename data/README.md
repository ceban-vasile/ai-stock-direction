# data/

This folder is created by the pipeline and is not committed. The market data comes from Alpaca and may not be redistributed.

```bash
uv run python -m ai_stock_direction.sp500
uv run python -m ai_stock_direction.collect --extra-symbols data/raw/other_sp500.txt
uv run python -m ai_stock_direction.eda
```

After these three commands it contains `raw/` (downloads) and `processed/dataset.csv` (the modelling table). See [docs/data.md](../docs/data.md) for every file and column.
