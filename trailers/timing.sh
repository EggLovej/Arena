#!/bin/sh
# Sets up ~/graphite-trailers and times real trailer frames on the Mac's GPU.
set -e
R=$HOME/graphite-trailers; cd $R
[ -d py ] || uv venv --python 3.13 py
VIRTUAL_ENV=$R/py uv pip install -q bpy==5.3.1 pillow numpy scipy OpenEXR opencv-python-headless
P=$R/py/bin/python
mkdir -p work && cp -n "$HOME/Documents/Codex/2026-10-17/for/outputs/bot-icons/graphite/"*.png work/ || true
export TR=$R/work REPO=$R/repo
cp $REPO/web/public/data/graphite/replays/crossroads.beast_ai.neural_ai.0.json work/match.json
cd $REPO/trailers/timing
$P -c "from PIL import Image;Image.new('RGBA',(6540,4440)).save('$TR/ink.png')"
$P relief.py; $P tex.py
for s in 24 64; do $P t1.py 1920 1080 $s $TR/time-t1-$s.png '[-30,905,3.25]' '[352,418]' 27.5 0.25 '[7.2,1.8,4.3]' 6500 | grep -E 'TIME|Error'; done
for s in 24 64; do $P t2.py 2048 857 $s $TR/time-t2-$s.exr | grep -E 'TIME|Error'; done
