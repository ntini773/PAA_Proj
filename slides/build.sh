#!/usr/bin/env bash
# Build slides/deck.html (one self-contained file, works offline) from src/deck.src.html.
# Inlines src/fonts.css at <!--FONTS--> and src/images.js at <!--IMAGES-->.
# Images: python slides/src/make_images.py <round2_1024 images dir> slides/src/images.js (needs Pillow).
# Fonts:  python slides/src/make_fonts.py slides/src/fonts/google.css slides/src/fonts.css
set -euo pipefail
cd "$(dirname "$0")"
src=src/deck.src.html
{
  sed '/<!--FONTS-->/,$d' "$src"
  echo '<style>'
  cat src/fonts.css
  echo '</style>'
  sed -n '/<!--FONTS-->/,/<!--IMAGES-->/p' "$src" | sed '1d;$d'
  echo '<script>'
  cat src/images.js
  echo '</script>'
  sed '1,/<!--IMAGES-->/d' "$src"
} > deck.html
echo "wrote $(pwd)/deck.html ($(wc -c < deck.html) bytes)"
