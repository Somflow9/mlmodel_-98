#!/bin/bash

# Production Deployment Script for Real Estate Predictive API Service
# This script automates the complete deployment process

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
SERVICE_NAME="real-estate-api"
SERVICE_USER="api_user"
SERVICE_GROUP="api_user"
INSTALL_DIR="/opt/real-estate-api"
LOG_DIR="/var/log/real-estate-api"
SERVICE_FILE="/etc/systemd/system/real-estate-api.service"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] $1${NC}"
}

warn() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] WARNING: $1${NC}"
}

error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ERROR: $1${NC}"
    exit 1
}

# Check if running as root
check_root() {
    if [[ $EUID -ne 0 ]]; then
        error "This script must be run as root (use sudo)"
    fi
}

# Check system requirements
check_requirements() {
    log "🔍 Checking system requirements..."
    
    # Check Python version
    if ! command -v python3 &> /dev/null; then
        error "Python 3 is not installed"
    fi
    
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
    if [[ $(echo "$PYTHON_VERSION >= 3.8" | bc -l) -eq 0 ]]; then
        error "Python 3.8+ is required, found: $PYTHON_VERSION"
    fi
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        error "Docker is not installed"
    fi
    
    # Check Docker Compose
    if ! command -v docker-compose &> /dev/null; then
        error "Docker Compose is not installed"
    fi
    
    # Check Nginx
    if ! command -v nginx &> /dev/null; then
        warn "Nginx is not installed - will install it"
    fi
    
    log "✅ System requirements check passed"
}

# Create service user
create_service_user() {
    log "👤 Creating service user..."
    
    if ! id "$SERVICE_USER" &>/dev/null; then
        useradd -r -s /bin/bash -d "$INSTALL_DIR" -m "$SERVICE_USER"
        log "✅ Created user: $SERVICE_USER"
    else
        log "✅ User already exists: $SERVICE_USER"
    fi
    
    # Create log directory
    mkdir -p "$LOG_DIR"
    chown "$SERVICE_USER:$SERVICE_GROUP" "$LOG_DIR"
    chmod 755 "$LOG_DIR"
}

# Setup project directory
setup_project() {
    log "📁 Setting up project directory..."
    
    # Create installation directory
    mkdir -p "$INSTALL_DIR"
    
    # Copy project files
    cp -r "$PROJECT_DIR"/* "$INSTALL_DIR/"
    
    # Set ownership
    chown -R "$SERVICE_USER:$SERVICE_GROUP" "$INSTALL_DIR"
    
    # Create necessary directories
    mkdir -p "$INSTALL_DIR"/{output_data,logs,models,data}
    chown -R "$SERVICE_USER:$SERVICE_GROUP" "$INSTALL_DIR"/{output_data,logs,models,data}
    
    log "✅ Project directory setup complete"
}

# Setup Python virtual environment
setup_python_env() {
    log "🐍 Setting up Python virtual environment..."
    
    cd "$INSTALL_DIR"
    
    # Create virtual environment
    sudo -u "$SERVICE_USER" python3 -m venv venv
    
    # Activate and install dependencies
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements_api.txt
    
    log "✅ Python environment setup complete"
}

# Setup environment file
setup_env() {
    log "⚙️  Setting up environment configuration..."
    
    if [ ! -f "$INSTALL_DIR/.env" ]; then
        if [ -f "$INSTALL_DIR/env.example" ]; then
            cp "$INSTALL_DIR/env.example" "$INSTALL_DIR/.env"
            warn "Please edit $INSTALL_DIR/.env with your production values"
        else
            warn "No .env file found. Please create one manually."
        fi
    fi
    
    # Set proper permissions
    chown "$SERVICE_USER:$SERVICE_GROUP" "$INSTALL_DIR/.env"
    chmod 600 "$INSTALL_DIR/.env"
}

# Setup systemd service
setup_systemd() {
    log "🔧 Setting up systemd service..."
    
    # Copy service file
    if [ -f "$PROJECT_DIR/systemd/real-estate-api.service" ]; then
        cp "$PROJECT_DIR/systemd/real-estate-api.service" "$SERVICE_FILE"
        
        # Update paths in service file
        sed -i "s|/opt/real-estate-api|$INSTALL_DIR|g" "$SERVICE_FILE"
        
        # Reload systemd
        systemctl daemon-reload
        
        # Enable service
        systemctl enable "$SERVICE_NAME"
        
        log "✅ Systemd service setup complete"
    else
        warn "Systemd service file not found, skipping systemd setup"
    fi
}

# Setup Nginx
setup_nginx() {
    log "🌐 Setting up Nginx..."
    
    # Install Nginx if not present
    if ! command -v nginx &> /dev/null; then
        apt-get update
        apt-get install -y nginx
    fi
    
    # Create Nginx configuration
    NGINX_CONF="/etc/nginx/sites-available/$SERVICE_NAME"
    NGINX_ENABLED="/etc/nginx/sites-enabled/$SERVICE_NAME"
    
    # Copy Nginx configuration
    if [ -f "$PROJECT_DIR/nginx/nginx.conf" ]; then
        cp "$PROJECT_DIR/nginx/nginx.conf" /etc/nginx/nginx.conf
    fi
    
    # Create site configuration
    cat > "$NGINX_CONF" << EOF
server {
    listen 80;
    server_name _;
    
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }
}
EOF
    
    # Enable site
    ln -sf "$NGINX_CONF" "$NGINX_ENABLED"
    
    # Test configuration
    nginx -t
    
    # Reload Nginx
    systemctl reload nginx
    
    log "✅ Nginx setup complete"
}

# Setup SSL certificates
setup_ssl() {
    log "🔐 Setting up SSL certificates..."
    
    # Generate self-signed certificates
    if [ -f "$PROJECT_DIR/scripts/generate-ssl.sh" ]; then
        cd "$PROJECT_DIR"
        chmod +x scripts/generate-ssl.sh
        ./scripts/generate-ssl.sh
    else
        warn "SSL generation script not found, skipping SSL setup"
    fi
}

# Build and start Docker services
setup_docker() {
    log "🐳 Setting up Docker services..."
    
    cd "$INSTALL_DIR"
    
    # Build images
    docker-compose build
    
    # Start services
    docker-compose up -d
    
    log "✅ Docker services started"
}

# Start systemd service
start_service() {
    log "🚀 Starting systemd service..."
    
    if [ -f "$SERVICE_FILE" ]; then
        systemctl start "$SERVICE_NAME"
        systemctl status "$SERVICE_NAME" --no-pager -l
        
        log "✅ Service started successfully"
    else
        warn "Systemd service file not found, skipping service start"
    fi
}

# Health check
health_check() {
    log "🏥 Performing health check..."
    
    # Wait for service to start
    sleep 10
    
    # Check if service is running
    if systemctl is-active --quiet "$SERVICE_NAME"; then
        log "✅ Systemd service is running"
    else
        warn "Systemd service is not running"
    fi
    
    # Check Docker services
    if docker-compose ps | grep -q "Up"; then
        log "✅ Docker services are running"
    else
        warn "Some Docker services are not running"
    fi
    
    # Test API endpoint
    if curl -f http://localhost:8000/health &>/dev/null; then
        log "✅ API health check passed"
    else
        warn "API health check failed"
    fi
    
    # Test Nginx
    if curl -f http://localhost/ &>/dev/null; then
        log "✅ Nginx is responding"
    else
        warn "Nginx is not responding"
    fi
}

# Display deployment summary
deployment_summary() {
    log "🎉 Deployment completed successfully!"
    echo ""
    echo -e "${BLUE}📋 DEPLOYMENT SUMMARY${NC}"
    echo "========================"
    echo -e "${GREEN}✅ Service User:${NC} $SERVICE_USER"
    echo -e "${GREEN}✅ Install Directory:${NC} $INSTALL_DIR"
    echo -e "${GREEN}✅ Log Directory:${NC} $LOG_DIR"
    echo -e "${GREEN}✅ Systemd Service:${NC} $SERVICE_NAME"
    echo ""
    echo -e "${BLUE}🚀 NEXT STEPS${NC}"
    echo "============="
    echo "1. Edit environment file: sudo nano $INSTALL_DIR/.env"
    echo "2. Check service status: sudo systemctl status $SERVICE_NAME"
    echo "3. View logs: sudo journalctl -u $SERVICE_NAME -f"
    echo "4. Test API: curl http://localhost:8000/health"
    echo "5. Access docs: http://localhost:8000/docs"
    echo ""
    echo -e "${BLUE}🔧 USEFUL COMMANDS${NC}"
    echo "=================="
    echo "• Start service: sudo systemctl start $SERVICE_NAME"
    echo "• Stop service: sudo systemctl stop $SERVICE_NAME"
    echo "• Restart service: sudo systemctl restart $SERVICE_NAME"
    echo "• View logs: sudo journalctl -u $SERVICE_NAME -f"
    echo "• Docker logs: docker-compose logs -f"
    echo "• Nginx status: sudo systemctl status nginx"
    echo ""
    echo -e "${BLUE}📊 MONITORING${NC}"
    echo "============="
    echo "• Prometheus: http://localhost:9090"
    echo "• Grafana: http://localhost:3000 (admin/admin123)"
    echo "• API Health: http://localhost:8000/health"
    echo "• Nginx Status: http://localhost/nginx-health"
}

# Main deployment function
main() {
    echo -e "${BLUE}🚀 Real Estate Predictive API - Production Deployment${NC}"
    echo "======================================================"
    echo ""
    
    check_root
    check_requirements
    create_service_user
    setup_project
    setup_python_env
    setup_env
    setup_systemd
    setup_nginx
    setup_ssl
    setup_docker
    start_service
    health_check
    deployment_summary
}

# Run main function
main "$@"
