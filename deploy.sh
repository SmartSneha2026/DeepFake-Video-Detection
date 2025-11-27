#!/bin/bash

# Deepfake Detection Backend Deployment Script
# This script sets up the complete backend system

set -e

echo "🚀 Deepfake Detection Backend Deployment Script"
echo "=============================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_status "Docker and Docker Compose are installed ✓"
}

# Create necessary directories
create_directories() {
    print_status "Creating project directories..."
    
    directories=(
        "data"
        "logs"
        "static/uploads"
        "static/results"
        "models/checkpoints"
        "models/pretrained"
        "tests"
    )
    
    for dir in "${directories[@]}"; do
        if [ ! -d "$dir" ]; then
            mkdir -p "$dir"
            print_status "Created directory: $dir"
        fi
    done
}

# Install Python dependencies
install_python_deps() {
    if command -v python3 &> /dev/null; then
        print_status "Installing Python dependencies..."
        pip install -r requirements.txt
    else
        print_warning "Python3 not found. Skipping Python installation."
    fi
}

# Build Docker containers
build_containers() {
    print_status "Building Docker containers..."
    docker-compose build --no-cache
}

# Start services
start_services() {
    print_status "Starting services..."
    docker-compose up -d
    
    # Wait for services to be ready
    print_status "Waiting for services to be ready..."
    sleep 30
    
    # Check health
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        print_status "✅ Services are running!"
        print_status "🌐 API: http://localhost:8000"
        print_status "📊 Dashboard: http://localhost:8000/dashboard"
        print_status "📋 API Docs: http://localhost:8000/docs"
    else
        print_warning "Services may not be ready yet. Please check logs with: docker-compose logs"
    fi
}

# Create sample data for testing
create_sample_data() {
    print_status "Creating sample data structure..."
    
    # Create sample configuration
    cp .env.example .env
    
    print_status "Created .env file from .env.example"
    print_warning "Please edit .env file with your specific configuration"
}

# Main deployment function
deploy() {
    echo ""
    echo "Starting deployment process..."
    echo ""
    
    check_docker
    create_directories
    create_sample_data
    
    # Ask user for deployment method
    echo ""
    echo "Choose deployment method:"
    echo "1. Docker (Recommended)"
    echo "2. Python (Manual)"
    echo ""
    
    read -p "Enter your choice (1 or 2): " choice
    
    case $choice in
        1)
            print_status "Deploying with Docker..."
            build_containers
            start_services
            ;;
        2)
            print_status "Deploying with Python..."
            install_python_deps
            print_status "Starting Python server..."
            python run.py
            ;;
        *)
            print_error "Invalid choice. Exiting."
            exit 1
            ;;
    esac
}

# Show usage
usage() {
    echo "Usage: $0 [OPTION]"
    echo ""
    echo "Options:"
    echo "  --docker     Deploy with Docker (default)"
    echo "  --python     Deploy with Python"
    echo "  --help       Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                    # Interactive deployment"
    echo "  $0 --docker          # Deploy with Docker"
    echo "  $0 --python          # Deploy with Python"
}

# Handle command line arguments
case "$1" in
    --docker)
        check_docker
        create_directories
        create_sample_data
        build_containers
        start_services
        ;;
    --python)
        create_directories
        create_sample_data
        install_python_deps
        python run.py
        ;;
    --help)
        usage
        ;;
    "")
        deploy
        ;;
    *)
        print_error "Unknown option: $1"
        usage
        exit 1
        ;;
esac

print_status "Deployment complete! 🎉"