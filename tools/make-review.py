"""Bundle this buildless frontend into one offline HTML file for user review.

Usage: python3 tools/make-review.py /absolute/path/PINN-Playground-preview.html
The editable frontend remains in web/. No training or network access is needed.
"""
from argparse import ArgumentParser
from pathlib import Path
import re

parser = ArgumentParser(description=__doc__)
parser.add_argument('destination', type=Path)
startup = parser.add_mutually_exclusive_group()
startup.add_argument('--architectures', action='store_true',
                     help='Open the offline copy in Represent a wave.')
startup.add_argument('--predictions', action='store_true',
                     help='Open the offline copy at the 1-cycle prediction comparison.')
startup.add_argument('--three-cycle', action='store_true',
                     help='Open the offline copy on the 3-cycle centerline comparison.')
startup.add_argument('--experiment', action='store_true',
                     help='Open the offline copy in Learn with physics.')
startup.add_argument('--wave-speed', action='store_true',
                     help='Open the offline copy in Discover the wave speed.')
startup.add_argument('--new-wave', action='store_true',
                     help='Open the offline copy in Predict a new wave.')
args = parser.parse_args()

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
if args.predictions or args.three_cycle:
    start = "window.WaveExperiments.open('representation').showPredictions(0);"
    if args.three_cycle:
        start += """document.querySelector('[data-rep-case="higher"]').click();"""
    scripts.append("if (!location.hash) {" + start + "}")
elif args.architectures or args.experiment or args.wave_speed or args.new_wave:
    track = 'physics'
    if args.architectures:
        track = 'representation'
    elif args.wave_speed:
        track = 'inverse'
    elif args.new_wave:
        track = 'operator'
    scripts.append("if (!location.hash) window.WaveExperiments.open('" + track + "');")
assert all('</script' not in code.lower() for code in scripts)
html = html.replace('</body>', '\n'.join('<script>\n' + code + '\n</script>' for code in scripts) + '\n</body>')
destination = args.destination.resolve()
destination.write_text(html)
print(f'Offline preview: {destination} ({len(scripts)} scripts embedded)')
