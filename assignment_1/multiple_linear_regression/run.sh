#!/bin/bash
# Runs multiple_linear_regression.py using the project's virtual environment.
# Creates the environment and installs the libraries the first time it runs.
#
# Usage:  ./run.sh

set -e

# Always work from the folder this script is in (handles spaces in the path)
cd "$(dirname "$0")"

# Create the virtual environment if it does not exist yet
if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
    echo "Installing libraries from requirements.txt..."
    .venv/bin/pip install -q -r requirements.txt
fi

echo "Running multiple_linear_regression.py..."
echo
.venv/bin/python multiple_linear_regression.py
