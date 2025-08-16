#!/bin/bash

# SSL Certificate Generation Script for Real Estate API
# This script generates self-signed SSL certificates for development/testing

set -e

# Configuration
CERT_DIR="nginx/ssl"
CERT_FILE="cert.pem"
KEY_FILE="key.pem"
COUNTRY="US"
STATE="California"
CITY="San Francisco"
ORG="Real Estate API"
ORG_UNIT="Development"
COMMON_NAME="localhost"
VALID_DAYS=365

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}🔐 SSL Certificate Generation Script${NC}"
echo "=========================================="

# Check if OpenSSL is installed
if ! command -v openssl &> /dev/null; then
    echo -e "${RED}❌ OpenSSL is not installed. Please install it first.${NC}"
    exit 1
fi

# Create SSL directory if it doesn't exist
if [ ! -d "$CERT_DIR" ]; then
    echo -e "${YELLOW}📁 Creating SSL directory: $CERT_DIR${NC}"
    mkdir -p "$CERT_DIR"
fi

# Check if certificates already exist
if [ -f "$CERT_DIR/$CERT_FILE" ] && [ -f "$CERT_DIR/$KEY_FILE" ]; then
    echo -e "${YELLOW}⚠️  SSL certificates already exist.${NC}"
    read -p "Do you want to regenerate them? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${GREEN}✅ Using existing certificates.${NC}"
        exit 0
    fi
    echo -e "${YELLOW}🔄 Regenerating SSL certificates...${NC}"
fi

# Generate private key
echo -e "${YELLOW}🔑 Generating private key...${NC}"
openssl genrsa -out "$CERT_DIR/$KEY_FILE" 2048

# Generate certificate signing request (CSR)
echo -e "${YELLOW}📝 Generating certificate signing request...${NC}"
openssl req -new -key "$CERT_DIR/$KEY_FILE" -out "$CERT_DIR/cert.csr" -subj "/C=$COUNTRY/ST=$STATE/L=$CITY/O=$ORG/OU=$ORG_UNIT/CN=$COMMON_NAME"

# Generate self-signed certificate
echo -e "${YELLOW}🎫 Generating self-signed certificate...${NC}"
openssl x509 -req -in "$CERT_DIR/cert.csr" -signkey "$CERT_DIR/$KEY_FILE" -out "$CERT_DIR/$CERT_FILE" -days $VALID_DAYS

# Clean up CSR file
rm "$CERT_DIR/cert.csr"

# Set proper permissions
chmod 600 "$CERT_DIR/$KEY_FILE"
chmod 644 "$CERT_DIR/$CERT_FILE"

# Verify certificate
echo -e "${YELLOW}🔍 Verifying certificate...${NC}"
openssl x509 -in "$CERT_DIR/$CERT_FILE" -text -noout | grep -E "(Subject:|Not Before:|Not After:|DNS:)"

echo -e "${GREEN}✅ SSL certificates generated successfully!${NC}"
echo "=========================================="
echo -e "${GREEN}📁 Certificate location: $CERT_DIR/$CERT_FILE${NC}"
echo -e "${GREEN}🔑 Private key location: $CERT_DIR/$KEY_FILE${NC}"
echo -e "${GREEN}⏰ Valid for: $VALID_DAYS days${NC}"
echo ""
echo -e "${YELLOW}⚠️  IMPORTANT NOTES:${NC}"
echo "1. These are self-signed certificates for development/testing only"
echo "2. Browsers will show security warnings - this is normal"
echo "3. For production, use certificates from a trusted CA (Let's Encrypt)"
echo "4. Keep the private key secure and never commit it to version control"
echo ""
echo -e "${GREEN}🚀 You can now start your Nginx service with SSL support!${NC}"

# Optional: Generate Let's Encrypt instructions
echo ""
echo -e "${YELLOW}🌐 For Production (Let's Encrypt):${NC}"
echo "1. Install certbot: sudo apt install certbot python3-certbot-nginx"
echo "2. Get certificate: sudo certbot --nginx -d yourdomain.com"
echo "3. Auto-renewal: sudo crontab -e (add: 0 12 * * * /usr/bin/certbot renew --quiet)"
