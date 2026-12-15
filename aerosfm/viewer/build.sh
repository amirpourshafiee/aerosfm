#!/bin/bash
# Rebuilds viewer.js (the bundled three.js viewer) from src/main.js. Needs node and npm.
set -e
cd "$(dirname "$0")"
[ -d node_modules ] || npm install --no-audit --no-fund
npx esbuild src/main.js --bundle --minify --format=iife --target=es2020 --outfile=viewer.js
cp src/style.css viewer.css
ls -la viewer.js viewer.css
