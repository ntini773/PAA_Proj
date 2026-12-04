"""Embed the deck fonts (latin subset) as base64 @font-face rules, so the deck works offline.

    curl -A "<desktop Chrome UA>" "<Google Fonts css2 URL from deck.src.html history>" -o slides/src/fonts/google.css
    python slides/src/make_fonts.py slides/src/fonts/google.css slides/src/fonts.css
Keeps only the /* latin */ blocks, downloads each woff2 once, and inlines it as a data URI.
"""
import base64
import re
import sys
import urllib.request


def main():
    src, out = sys.argv[1], sys.argv[2]
    css = open(src).read()
    blocks = re.findall(r"/\* latin \*/\s*(@font-face\s*\{.*?\})", css, re.S)
    cache, rules = {}, []
    for b in blocks:
        url = re.search(r"url\((https://[^)]+)\)", b).group(1)
        if url not in cache:
            with urllib.request.urlopen(url) as r:
                cache[url] = "data:font/woff2;base64," + base64.b64encode(r.read()).decode()
        rules.append(b.replace(url, cache[url]))
    open(out, "w").write("\n".join(rules) + "\n")
    print(f"{len(rules)} @font-face rules, {len(cache)} files, {sum(map(len, cache.values())) // 1024} KB")


if __name__ == "__main__":
    main()
