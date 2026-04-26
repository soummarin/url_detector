#!/bin/bash

echo "Starting Malicious URL Detector..."

# Check if port 5000 is in use
PORT_PID=$(lsof -t -i:5000)
if [ ! -z "$PORT_PID" ]; then
    echo "Port 5000 is already in use by PID $PORT_PID. Killing it..."
    kill -9 $PORT_PID
fi

# Start the Flask server in the background
echo "Launching Flask server..."
python3 server.py &
SERVER_PID=$!

echo "Waiting for server to initialize..."
sleep 3

# Check if server is up
if curl -s http://127.0.0.1:5000/api/health > /dev/null; then
    echo "✅ Server is ONLINE!"
else
    echo "❌ Server failed to start."
    kill $SERVER_PID
    exit 1
fi

echo ""
echo "--------------------------------------------------"
echo "PROJECT IS RUNNING!"
echo "1. The API is active at http://127.0.0.1:5000"
echo "2. To use the interface, open this file in your browser:"
echo "   $(pwd)/interface/index.html"
echo "--------------------------------------------------"
echo ""
echo "Press Ctrl+C to stop the server."

# Keep script running to maintain the background process
wait $SERVER_PID
