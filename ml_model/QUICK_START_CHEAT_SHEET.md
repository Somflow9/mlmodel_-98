# Quick Start Cheat Sheet
## Real Estate ML Pipeline - Hands-Free Autonomous Mode

**What It Does:** Fully autonomous ML pipeline that continuously monitors `input_data/` folder for new CSV files, automatically processes them through the complete ML workflow (data loading → feature engineering → model training/prediction → SHAP analysis), and delivers predictions, SHAP plots, logs, and email reports with **zero manual intervention**.

---

## 🚀 **Environment Setup (2 min)**

### Python & Dependencies
```bash
# Python 3.8+ required
python -m venv ml_env
source ml_env/bin/activate  # Linux/Mac
ml_env\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Required Folders (Auto-created)
```
project_root/
├── input_data/     # Drop CSV files here
├── output_data/    # Results saved here
├── logs/           # Log files
└── ml_model/       # Pipeline scripts
```

### Email Configuration (Optional)
```yaml
# Copy config_example.yaml → my_config.yaml
email:
  enabled: true
  smtp_server: "smtp.gmail.com"
  smtp_port: 587
  username: "your_email@gmail.com"
  password: "your_app_password"  # Use app password, not regular
  recipients: ["user@company.com"]
```

---

## ⚡ **Deployment Commands (1 min)**

### Start Pipeline
```bash
cd ml_model
python hands_free_pipeline.py                    # Foreground
python hands_free_pipeline.py --config-file my_config.yaml  # Custom config
```

### Background Deployment
```bash
# Linux/Mac: Screen
screen -S ml_pipeline
python hands_free_pipeline.py
# Detach: Ctrl+A, D | Reattach: screen -r ml_pipeline

# Linux: Systemd
sudo systemctl start ml-pipeline
sudo systemctl status ml-pipeline

# Windows: Task Scheduler or NSSM
```

### Stop/Restart
```bash
# Graceful shutdown
Ctrl+C                    # Foreground
sudo systemctl stop ml-pipeline    # Systemd

# Force restart
pkill -f hands_free_pipeline.py
python hands_free_pipeline.py
```

---

## 📁 **Usage (30 seconds)**

### Add Data for Processing
```bash
# Simply copy CSV files to input folder
cp new_properties.csv input_data/
# Pipeline automatically detects and processes new files
```

### Output Locations
```
output_data/
├── new_properties_predictions.csv    # Predictions + original data
├── new_properties_shap.png          # SHAP analysis plot
├── new_properties_summary.txt       # Processing summary
└── logs/hands_free_pipeline.log     # Main pipeline log
```

### Email Reports
- **Automatic**: Sent after each file is processed
- **Content**: Processing status, statistics, all output files as attachments
- **Recipients**: Configured in YAML config file

---

## 📊 **Monitoring & Maintenance (1 min)**

### Check Logs
```bash
# Real-time monitoring
tail -f logs/hands_free_pipeline.log

# Search for errors/warnings
grep "ERROR" logs/hands_free_pipeline.log
grep "WARNING" logs/hands_free_pipeline.log

# Monitor specific file processing
grep "new_properties.csv" logs/hands_free_pipeline.log
```

### System Health
```bash
# Health checks (automatic every 30 min)
grep "Health check" logs/hands_free_pipeline.log
grep "Disk usage" logs/hands_free_pipeline.log
grep "Memory usage" logs/hands_free_pipeline.log

# Performance reports (hourly)
grep "Performance report" logs/hands_free_pipeline.log
```

### Processing History
```bash
# View all processed files
cat processed_files.json | python -m json.tool

# Check specific file status
grep "new_properties.csv" processed_files.json
```

---

## 🔧 **Troubleshooting (30 seconds)**

### Common Errors & Fixes
```bash
# Import Error: "No module named 'config'"
cd ml_model  # Ensure running from correct directory

# Permission Error: "Permission denied"
chmod 755 logs/ output_data/ input_data/

# Memory Error: "MemoryError"
# Reduce concurrent processing in config:
# processing.max_concurrent_files: 1
# processing.shap_sample_size: 50

# Email Error: "SMTPAuthenticationError"
# Use app password, not regular password for Gmail
```

### Recovery from Failures
```bash
# Failed files remain in input folder for retry
ls input_data/

# Check processing history for failed files
grep "Processing failed" logs/hands_free_pipeline.log

# Manual retry: Remove from processed_files.json and restart
```

---

## ⚡ **Scaling & Performance (30 seconds)**

### Multi-threaded Processing
```yaml
# Increase throughput
processing:
  max_concurrent_files: 4      # Default: 2
  shap_sample_size: 100        # Default: 200 (faster processing)

# Optimize monitoring
monitoring:
  monitor_interval: 5          # Default: 10s (faster detection)
  file_stability_delay: 3      # Default: 5s (faster processing)
```

### Performance Tips
- **Large datasets**: Reduce `max_concurrent_files` to 1, use smaller `shap_sample_size`
- **Memory optimization**: Monitor memory usage, increase system RAM if needed
- **Storage**: Use SSD for I/O intensive operations
- **Monitoring**: Adjust health check intervals based on system load

---

## 🎯 **Success Indicators**

### ✅ **Pipeline Running Successfully**
- Log shows: "Background processing service started"
- Input folder monitoring active
- System health checks running
- No ERROR messages in logs

### ✅ **Processing Working**
- CSV files in `input_data/` are automatically processed
- Output files appear in `output_data/`
- Email reports sent (if configured)
- Processing history updated in `processed_files.json`

---

## 📋 **5-Minute Deployment Checklist**

- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Pipeline started (`python hands_free_pipeline.py`)
- [ ] Input folder created and accessible
- [ ] Test CSV file dropped in `input_data/`
- [ ] Processing confirmed (output files generated)
- [ ] Logs monitored for errors
- [ ] Email configuration tested (if enabled)

---

**🎉 Pipeline is now fully autonomous! Drop CSV files in `input_data/` and watch the magic happen automatically.**

**Need more details?** See `PRODUCTION_DEPLOYMENT_GUIDE.md` for comprehensive documentation.
