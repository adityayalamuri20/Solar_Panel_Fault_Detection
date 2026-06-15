#!/bin/bash

echo "=================================="
echo "  SolarSense Demo Script"
echo "  Sends fabricated sensor data"
echo "  to Flask server on port 5000"
echo "=================================="
echo ""

echo "--- [1/6] Normal Operation ---"
curl -s -X POST http://localhost:5000/data \
  -H "Content-Type: application/json" \
  -d '{"V":11.8,"I":0.17,"P":2.0,"T":38.0,"FF":0.74}' | python3 -m json.tool
echo ""
echo "Press ENTER to continue to next fault..."
read

echo "--- [2/6] Soiling Fault ---"
curl -s -X POST http://localhost:5000/data \
  -H "Content-Type: application/json" \
  -d '{"V":11.5,"I":0.09,"P":1.03,"T":40.0,"FF":0.70}' | python3 -m json.tool
echo ""
echo "Press ENTER to continue to next fault..."
read

echo "--- [3/6] Partial Shading Fault ---"
curl -s -X POST http://localhost:5000/data \
  -H "Content-Type: application/json" \
  -d '{"V":8.5,"I":0.10,"P":0.85,"T":36.0,"FF":0.67}' | python3 -m json.tool
echo ""
echo "Press ENTER to continue to next fault..."
read

echo "--- [4/6] Hotspot Fault ---"
curl -s -X POST http://localhost:5000/data \
  -H "Content-Type: application/json" \
  -d '{"V":8.0,"I":0.09,"P":0.72,"T":85.0,"FF":0.65}' | python3 -m json.tool
echo ""
echo "Press ENTER to continue to next fault..."
read

echo "--- [5/6] Bypass Diode Failure ---"
curl -s -X POST http://localhost:5000/data \
  -H "Content-Type: application/json" \
  -d '{"V":3.0,"I":0.02,"P":0.06,"T":45.0,"FF":0.60}' | python3 -m json.tool
echo ""
echo "Press ENTER to continue to next fault..."
read

echo "--- [6/6] Back to Normal ---"
curl -s -X POST http://localhost:5000/data \
  -H "Content-Type: application/json" \
  -d '{"V":12.1,"I":0.18,"P":2.18,"T":39.0,"FF":0.75}' | python3 -m json.tool
echo ""
echo "=================================="
echo "  Demo Complete"
echo "=================================="
