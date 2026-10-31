"""Bundle this buildless frontend into one offline HTML file for user review.

Usage: python3 tools/make-review.py /absolute/path/PINN-Playground-preview.html
The editable frontend remains in web/. No training or network access is needed.
"""
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[1]
web = root / 'web'
html = (web / 'index.html').read_text()
scripts = []

def inline_style(match):
    path = web / match.group(1)
    return '<style>\n' + path.read_text() + '\n</style>'

def collect_script(match):
    scripts.append((web / match.group(1)).read_text())
    return ''

html = re.sub(r'<link rel="stylesheet" href="([^"]+)"\s*/>', inline_style, html)
html = re.sub(r'<script defer src="([^"]+)"></script>', collect_script, html)
assert all('</script' not in code.lower() for code in scripts)
html = html.replace('</body>', '\n'.join('<script>\n' + code + '\n</script>' for code in scripts) + '\n</body>')
destination = Path(sys.argv[1]).resolve()
destination.write_text(html)
print(f'Offline preview: {destination} ({len(scripts)} original scripts embedded)')
