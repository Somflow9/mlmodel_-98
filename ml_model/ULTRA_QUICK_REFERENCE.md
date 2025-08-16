# Ultra-Quick Reference
## Hands-Free ML Pipeline - 2-Minute Deployment

```
1. python -m venv ml_env && source ml_env/bin/activate && pip install -r requirements.txt
2. cd ml_model && python hands_free_pipeline.py
3. Drop CSV files in: input_data/ (auto-created)
4. Find outputs in: output_data/ (predictions, SHAP plots, summaries)
5. Monitor: tail -f logs/hands_free_pipeline.log
```

**Background mode:** `screen -S ml_pipeline` then run line 2, detach with `Ctrl+A, D`

**Stop:** `Ctrl+C` (foreground) or `pkill -f hands_free_pipeline.py` (background)
