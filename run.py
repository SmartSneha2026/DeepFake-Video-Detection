#!/usr/bin/env python3
"""
Entry point for the deepfake detection backend
"""

import os
import sys
import uvicorn
from pathlib import Path

def main():
    """Main entry point"""
    # Add project root to Python path
    project_root = Path(__file__).parent
    sys.path.insert(0, str(project_root))
    
    # Set environment variables
    os.environ.setdefault('PYTHONPATH', str(project_root))
    
    # Configuration
    host = os.getenv('API_HOST', '0.0.0.0')
    port = int(os.getenv('API_PORT', 8000))
    debug = os.getenv('DEBUG', 'True').lower() == 'true'
    
    print("🚀 Starting Deepfake Detection Backend...")
    print(f"📡 Server: http://{host}:{port}")
    print(f"🔧 Debug mode: {debug}")
    print(f"📊 Dashboard: http://{host}:{port}/dashboard")
    print(f"📋 API Docs: http://{host}:{port}/docs")
    
    # Run the application
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )

if __name__ == "__main__":
    main()