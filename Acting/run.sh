#!/bin/bash

echo ""
echo "============================================================"
echo " Acting AI - Face Expression Detector"
echo "============================================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python not found. Please install Python 3.8+"
    exit 1
fi

echo "Installing dependencies..."
python3 -m pip install -q flask opencv-python numpy pillow

echo ""
echo "============================================================"
echo " Starting server..."
echo "============================================================"
echo ""
echo "Opening: http://localhost:5000"
echo ""
echo "Press Ctrl+C to stop"
echo ""

sleep 2

# Try to open browser
if command -v xdg-open &> /dev/null; then
    xdg-open http://localhost:5000
elif command -v open &> /dev/null; then
    open http://localhost:5000
fi

python3 app.py
