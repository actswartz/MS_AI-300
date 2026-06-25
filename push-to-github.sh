#!/bin/bash
# push-to-github.sh — Stage, commit, and push the AI-300 course repo to GitHub.
#
# Prerequisites:
#   1. Create the repo first at https://github.com/new
#        Name:        MS_AI-300
#        Description: Microsoft AI-300 MLOps Engineer Associate — Course labs, Bicep templates, and starter code
#        Visibility:  Public
#        Do NOT initialize with README (repo already has one)
#        Click "Create repository"
#
#   2. Run this script from the repo folder:
#        cd "courses/AI-300/repo"
#        bash push-to-github.sh

set -e

REMOTE_URL="https://github.com/actswartz/MS_AI-300.git"

echo "=== AI-300 GitHub push script ==="
echo ""

# Remove stale git lock if present (safe — only removes zero-byte lock)
LOCK=".git/index.lock"
if [ -f "$LOCK" ]; then
  if [ ! -s "$LOCK" ]; then
    echo "Removing stale git lock file..."
    rm -f "$LOCK"
  else
    echo "ERROR: $LOCK is non-empty — another git process may be running. Abort."
    exit 1
  fi
fi

echo "Staging all changes..."
git add lab-guides/ labs/ README.md push-to-github.sh

echo "Committing..."
git commit -m "Add 17 lab guides (MD + PDF), update README, add scaffold lab folders

- lab-guides/: 17 markdown lab guides (readable on GitHub)
- lab-guides/pdfs/: 17 PDF lab guides (downloadable, 1.2 MB total)
- labs/lab01-lab17: scaffold folders for student work
- README: updated to show all 17 labs with module/domain mapping
- All labs cover AI-300 domains D1-D5 (Azure MLOps & GenAIOps)"

echo ""
echo "Adding remote: $REMOTE_URL"
git remote add origin "$REMOTE_URL" 2>/dev/null || git remote set-url origin "$REMOTE_URL"

echo "Pushing main branch..."
git push -u origin main

echo ""
echo "Done! Repo live at: https://github.com/actswartz/MS_AI-300"
echo ""
echo "Direct links:"
echo "  Lab guides (MD):  https://github.com/actswartz/MS_AI-300/tree/main/lab-guides"
echo "  Lab guides (PDF): https://github.com/actswartz/MS_AI-300/tree/main/lab-guides/pdfs"
echo "  Bicep templates:  https://github.com/actswartz/MS_AI-300/tree/main/bicep"
