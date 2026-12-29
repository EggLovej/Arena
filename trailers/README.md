# The Graphite trailers

Two short films of one real match, Apex against Instinct on Crossroads, made
from code with Blender's Python module.

- **The Standoff** (`t1/`, 57 s, 1920 x 1080): the real board as an old paper map
  on a desk. Every number, move and clock reading comes from the recorded match.
- **The First Move** (`t2/`, 92 s, 1920 x 804): the same match as it should feel,
  with a narrator.

```sh
uv pip install bpy==5.3.1 pillow numpy scipy OpenEXR opencv-python-headless
python render.py t1/s01 t1/s02 ... --out FRAMES        # hours on a laptop's GPU; carries on where it stopped
python edit.py standoff FRAMES standoff.wav the-standoff.mp4
python edit.py first-move FRAMES first-move.wav the-first-move.mp4
```

`audio/` makes the two sound files. `$TR` (or `~/graphite-trailers/work`) holds
what is not in git: `match.json`, the replay
`web/public/data/graphite/replays/crossroads.beast_ai.neural_ai.0.json`, and the
bots' portraits at 1254 pixels with the reliefs made from them. The project's
files keep a copy in `trailers/source/work`.

| File | What it holds |
| --- | --- |
| `t1/s01.py` to `s10.py`, `t2/s01.py` to `s12.py` | one shot each: its length, its scene and what moves |
| `run.py`, `render.py` | render one shot, or a list of shots |
| `scene.py` | what both films build with: meshes, materials, light, camera |
| `desk.py`, `desk_ink.py`, `desk_grade.py` | The Standoff's desk, its inked map, and the finish |
| `world.py`, `soldiers.py`, `grade.py` | The First Move's giants and armies, and the finish: sky, fog, glow, tone |
| `edit.py` | the cut: cards, held ending, sound |
