# Production Deployment Guide
## Real Estate Predictive API Service

**Version:** 1.0.0  
**Last Updated:** December 2024  
**Target Audience:** DevOps Engineers, System Administrators, ML Engineers  

---

## Table of Contents

1. [Overview](#1-overview)
2. [Prerequisites](#2-prerequisites)
3. [Quick Deployment](#3-quick-deployment)
4. [Detailed Deployment Steps](#4-detailed-deployment-steps)
5. [Configuration](#5-configuration)
6. [Monitoring & Logging](#6-monitoring--logging)
7. [Scaling & Performance](#7-scaling--performance)
8. [Security](#8-security)
9. [Backup & Recovery](#9-backup--recovery)
10. [Troubleshooting](#10-troubleshooting)
11. [Maintenance](#11-maintenance)

---

## 1. Overview

### 1.1 What This Guide Covers
This guide provides **complete production deployment instructions** for the Real Estate Predictive API Service, including:

- **Docker-based deployment** with orchestration
- **Systemd service management** for auto-restart and monitoring
- **Nginx reverse proxy** with SSL/TLS support
- **Monitoring stack** (Prometheus + Grafana)
- **Production security** and performance optimization
- **Automated deployment scripts** for rapid setup

### 1.2 Architecture Overview
```
Internet → Nginx (SSL/TLS) → FastAPI Service → ML Pipeline
                ↓
        Monitoring (Prometheus + Grafana)
                ↓
        Logging & Alerting
```

---

## 2. Prerequisites

### 2.1 System Requirements
- **OS**: Ubuntu 20.04+ / CentOS 8+ / RHEL 8+
- **CPU**: 4+ cores (2.0+ GHz)
- **RAM**: 8GB+ (16GB recommended)
- **Storage**: 50GB+ available space
- **Network**: Stable internet connection

### 2.2 Software Requirements
```bash
# Core dependencies
Python 3.8+
Docker 20.10+
Docker Compose 2.0+
Nginx 1.18+
OpenSSL 1.1.1+

# Optional but recommended
Redis 6.0+
PostgreSQL 13+
```

### 2.3 Pre-installation Checklist
- [ ] Server has root/sudo access
- [ ] Firewall configured (ports 80, 443, 8000, 9090, 3000)
- [ ] Domain name configured (for production SSL)
- [ ] SSL certificates ready (Let's Encrypt recommended)
- [ ] Backup strategy planned

---

## 3. Quick Deployment

### 3.1 Automated Deployment (Recommended)
```bash
# Clone or download the project
cd /path/to/real-estate-ai-project

# Make deployment script executable
chmod +x ml_model/scripts/deploy.sh

# Run automated deployment
sudo ./ml_model/scripts/deploy.sh
```

### 3.2 Manual Deployment Steps
```bash
# 1. Setup environment
sudo ./ml_model/scripts/deploy.sh --setup-only

# 2. Configure environment variables
sudo nano /opt/real-estate-api/.env

# 3. Start services
sudo ./ml_model/scripts/deploy.sh --start-only
```

---

## 4. Detailed Deployment Steps

### 4.1 Project Setup
```bash
# Navigate to project directory
cd ml_model

# Create necessary directories
mkdir -p {nginx/{ssl,logs,conf.d},monitoring,scripts,systemd}

# Set proper permissions
chmod +x scripts/*.sh
```

### 4.2 Environment Configuration
```bash
# Copy environment template
cp env.example .env

# Edit with production values
nano .env

# Key configurations to update:
# - SECRET_KEY (generate secure random string)
# - SMTP credentials for email notifications
# - Database passwords
# - API keys for external services
```

### 4.3 Docker Deployment
```bash
# Build and start all services
docker-compose up -d

# Verify services are running
docker-compose ps

# Check logs
docker-compose logs -f real-estate-api
```

### 4.4 Systemd Service Setup
```bash
# Copy service file
sudo cp systemd/real-estate-api.service /etc/systemd/system/

# Reload systemd
sudo systemctl daemon-reload

# Enable and start service
sudo systemctl enable real-estate-api
sudo systemctl start real-estate-api

# Check status
sudo systemctl status real-estate-api
```

### 4.5 Nginx Configuration
```bash
# Copy Nginx configuration
sudo cp nginx/nginx.conf /etc/nginx/

# Test configuration
sudo nginx -t

# Reload Nginx
sudo systemctl reload nginx
```

### 4.6 SSL Certificate Setup
```bash
# Generate self-signed certificates (development)
./scripts/generate-ssl.sh

# For production (Let's Encrypt)
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d yourdomain.com
```

---

## 5. Configuration

### 5.1 Environment Variables
```bash
# Core API settings
ENVIRONMENT=production
LOG_LEVEL=info
WORKERS=4
MAX_REQUESTS=1000

# Database settings
POSTGRES_HOST=postgres
POSTGRES_PASSWORD=secure_password_123

# Email settings
SMTP_HOST=smtp.gmail.com
SMTP_USERNAME=your_email@gmail.com
SMTP_PASSWORD=your_app_password

# Security
SECRET_KEY=your_super_secret_key_here
API_KEY=your_api_key_here
```

### 5.2 Docker Compose Configuration
```yaml
# Key settings in docker-compose.yml
services:
  real-estate-api:
    environment:
      - ENVIRONMENT=production
      - WORKERS=4
      - MAX_REQUESTS=1000
    deploy:
      resources:
        limits:
          memory: 2G
          cpus: '2.0'
```

### 5.3 Nginx Configuration
```nginx
# Key optimizations in nginx.conf
worker_processes auto;
worker_connections 1024;
gzip on;
gzip_comp_level 6;
client_max_body_size 100M;
```

---

## 6. Monitoring & Logging

### 6.1 Service Monitoring
```bash
# Check service status
sudo systemctl status real-estate-api

# View real-time logs
sudo journalctl -u real-estate-api -f

# Check Docker services
docker-compose ps
docker-compose logs -f
```

### 6.2 Prometheus Monitoring
```bash
# Access Prometheus
http://localhost:9090

# Key metrics to monitor:
# - API response times
# - Request rates
# - Error rates
# - Resource usage (CPU, memory)
```

### 6.3 Grafana Dashboards
```bash
# Access Grafana
http://localhost:3000
# Default: admin/admin123

# Pre-configured dashboards:
# - API Performance
# - System Resources
# - ML Pipeline Metrics
```

### 6.4 Log Management
```bash
# API logs
tail -f /opt/real-estate-api/logs/api.log

# Nginx logs
sudo tail -f /var/log/nginx/access.log
sudo tail -f /var/log/nginx/error.log

# System logs
sudo journalctl -u real-estate-api -f
```

---

## 7. Scaling & Performance

### 7.1 Horizontal Scaling
```bash
# Scale API service
docker-compose up -d --scale real-estate-api=3

# Update Nginx upstream
# Add more backend servers in nginx.conf
upstream api_backend {
    server real-estate-api:8000 max_fails=3 fail_timeout=30s;
    server real-estate-api-2:8000 max_fails=3 fail_timeout=30s;
    server real-estate-api-3:8000 max_fails=3 fail_timeout=30s;
}
```

### 7.2 Performance Optimization
```bash
# Increase workers
WORKERS=8
MAX_REQUESTS=2000

# Optimize Gunicorn settings
--worker-class uvicorn.workers.UvicornWorker
--max-requests 2000
--max-requests-jitter 200
--timeout 120
```

### 7.3 Resource Management
```bash
# Monitor resource usage
htop
docker stats

# Set resource limits
deploy:
  resources:
    limits:
      memory: 4G
      cpus: '4.0'
```

---

## 8. Security

### 8.1 SSL/TLS Configuration
```bash
# Generate strong SSL configuration
openssl dhparam -out /etc/nginx/dhparam.pem 2048

# Update Nginx SSL settings
ssl_protocols TLSv1.2 TLSv1.3;
ssl_ciphers ECDHE-RSA-AES128-GCM-SHA256:ECDHE-RSA-AES256-GCM-SHA384;
ssl_prefer_server_ciphers off;
```

### 8.2 Firewall Configuration
```bash
# Configure UFW firewall
sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw allow 8000/tcp
sudo ufw enable
```

### 8.3 Security Headers
```nginx
# Security headers in Nginx
add_header X-Frame-Options "SAMEORIGIN" always;
add_header X-Content-Type-Options "nosniff" always;
add_header X-XSS-Protection "1; mode=block" always;
add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;
```

---

## 9. Backup & Recovery

### 9.1 Backup Strategy
```bash
# Database backup
docker exec postgres pg_dump -U api_user real_estate_api > backup_$(date +%Y%m%d).sql

# Model files backup
tar -czf models_backup_$(date +%Y%m%d).tar.gz models/

# Configuration backup
tar -czf config_backup_$(date +%Y%m%d).tar.gz .env nginx/ systemd/
```

### 9.2 Recovery Procedures
```bash
# Restore database
docker exec -i postgres psql -U api_user real_estate_api < backup_20241217.sql

# Restore models
tar -xzf models_backup_20241217.tar.gz

# Restart services
sudo systemctl restart real-estate-api
docker-compose restart
```

---

## 10. Troubleshooting

### 10.1 Common Issues

#### Service Won't Start
```bash
# Check systemd status
sudo systemctl status real-estate-api

# Check logs
sudo journalctl -u real-estate-api -n 50

# Check dependencies
sudo systemctl status postgresql redis
```

#### Docker Issues
```bash
# Check Docker status
sudo systemctl status docker

# Check container logs
docker-compose logs real-estate-api

# Restart containers
docker-compose down && docker-compose up -d
```

#### Nginx Issues
```bash
# Test configuration
sudo nginx -t

# Check error logs
sudo tail -f /var/log/nginx/error.log

# Restart Nginx
sudo systemctl restart nginx
```

### 10.2 Performance Issues
```bash
# Check resource usage
htop
docker stats

# Check API response times
curl -w "@curl-format.txt" -o /dev/null -s "http://localhost:8000/health"

# Monitor logs for errors
sudo journalctl -u real-estate-api -f | grep ERROR
```

---

## 11. Maintenance

### 11.1 Regular Maintenance Tasks
```bash
# Daily
- Check service status
- Monitor error logs
- Verify health endpoints

# Weekly
- Review performance metrics
- Check disk usage
- Update security patches

# Monthly
- Review and rotate logs
- Update SSL certificates
- Performance optimization review
```

### 11.2 Update Procedures
```bash
# Update application
git pull origin main
docker-compose build
docker-compose up -d

# Update system packages
sudo apt update && sudo apt upgrade

# Restart services
sudo systemctl restart real-estate-api
sudo systemctl restart nginx
```

### 11.3 Health Checks
```bash
# API health
curl http://localhost:8000/health

# Nginx health
curl http://localhost/nginx-health

# Docker health
docker-compose ps

# System health
systemctl is-active real-estate-api
```

---

## Summary

This **Production Deployment Guide** provides everything needed to deploy your Real Estate Predictive API Service in a production environment:

✅ **Complete deployment automation** with scripts  
✅ **Production-ready configurations** for all components  
✅ **Monitoring and logging** setup  
✅ **Security best practices** implementation  
✅ **Scaling and performance** optimization  
✅ **Backup and recovery** procedures  
✅ **Comprehensive troubleshooting** guide  

**Next Steps:**
1. **Review prerequisites** and system requirements
2. **Run automated deployment** script
3. **Configure environment** variables
4. **Test all endpoints** and monitoring
5. **Set up SSL certificates** for production
6. **Configure monitoring** and alerting
7. **Implement backup** strategy

Your API service is now ready for **production deployment** with enterprise-grade reliability, security, and monitoring! 🚀
