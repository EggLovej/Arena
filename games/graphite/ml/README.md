# ml/ — a learned agent for the game

The networks behind Instinct (`ais/neural_ai.py`) and Apex (`ais/beast_ai.py`):
what they see, how they are trained and measured, and how they play. All
commands run from the game directory through one entry point:

```bash
.venv/bin/python -m ml                 # list the commands
.venv/bin/python -m ml <command> --help
```

## Train, measure, promote

The main line, as the committed networks were made:

```bash
# 1. Copy a scripted teacher (strategic_ai), 2. then get better by playing itself
.venv/bin/python -m ml train imitation --run teacher
.venv/bin/python -m ml train selfplay --run student --init ml/runs/teacher/best.pt
# 3. Rate its saved rounds against the scripted bots, on one scale with other runs
.venv/bin/python -m ml compare --name student --run "student/seed 0=ml/runs/student" --rounds 0 50 100
# 4. Play the best round against the current Apex, on maps no trainer has looked at
.venv/bin/python -m ml evaluate --candidate "network:ml/runs/student/round_0100.pt?temperature=0.2" \
    --opponents beast_ai --skip-generated 30
# 5. Promote it: copy it over the network a bot plays, and update the table in checkpoints/README.md
cp ml/runs/student/round_0100.pt checkpoints/beast_ai.pt
```

Two tests then check the promoted network: `python -m pytest -q ml/tests/test_numpy_model.py`
(the website's copy of the network scores it as PyTorch does) and, from the repository root,
`python -m pytest -q platform/tests/test_graphite.py -k committed_networks` (both bots play their
networks through the Arena). Instinct's network also makes Atlas's forecasts (`ais/atlas_ai.py`).

In the game window the bots play your newest work first: Instinct plays `ml/runs/latest.pt`
(the newest round of the most recently started run) unless `NEURAL_AI_CHECKPOINT` names
another file, and Apex plays whatever `ml/runs/beast.json` names (`ml beast set`). Without
those, and always in the Arena, they play the files in `checkpoints/`.

How the committed networks were made is in their own history (`ml checkpoint show FILE`):

- `checkpoints/neural_ai.pt`: 20 epochs imitating `strategic_ai` (600 games), then 500
  self-play rounds of 96 games.
- `checkpoints/beast_ai.pt`: free amounts and the v2 inputs (`ml checkpoint new FILE --set
  amounts=free feature_set=v2`), 800 self-play rounds from scratch, then twice a send limit
  lowered step by step: `--min-send-gap 10` (250 rounds, the second time 100), then 9, 8, … 2
  and none, 50 rounds each. Apex plays it at temperature 0.2.

## More than two players

Self-play can seat more players: `--players 2 3 4` mixes the counts game by game, a game of
n counting as n/2 of `--games-per-round`. A seat's result is its placement, from +1 for the
winner to -1 for the first player out (`evaluation/evaluate.py: placements`); players still in
at the time limit are ranked by production, so waiting does not pay. The trainer's evaluation
then also reports, per player count, the score, the game length and how often the time limit
was reached (a sign of passive play).

The networks see the clock as a share of the match's time limit, so it reads 1 at the end of a
short match and a long one alike. (Networks trained before 2026-12-29 saw seconds / 180, the same
number in a three-minute match.)

The v2 inputs see every enemy as one. Two feature sets add columns for more players (see
`encoding/state_encoder.py`): `v3_shares` measures the two global shares against the strongest
single enemy as well, and `v3` adds the owner link (each enemy base carries how its owner compares
with me), the largest single enemy's incoming units and ranked globals; with `same_owner=yes` the
network also sees which bases one player owns. `ml checkpoint widen` gives an existing network
these inputs at zero weight, so it plays exactly as before until training moves them:

```bash
.venv/bin/python -m ml checkpoint widen checkpoints/beast_ai.pt ml/runs/apex_v3.pt --set feature_set=v3 same_owner=yes
.venv/bin/python -m ml train selfplay --run ffa --init ml/runs/apex_v3.pt --players 2 3 4 \
    --opponents self strategic_ai "starting model" "earlier model" \
    --value-only-rounds 15 --learning-rate 0.00003 --hold-weight 3 --material-hint 0 --entropy-weight 0.001
```

The opponents other than `self` take every seat but the network's, so copies of the network
cannot learn to leave each other alone.

## Playing without PyTorch

The website plays the bots in the visitor's browser, where PyTorch cannot run, so
`play/numpy_agent.py` plays the network in numpy. `play/numpy_model.py` repeats its forward pass
(`models/graph_transformer.py` and `models/interface.py`), and `play/numpy_policy.py` repeats
`choose` (`models/policy.py`) and `models/amounts.py`. A change to one has to be made in its copy
too; `tests/test_numpy_model.py` fails until it is.

In the browser numpy multiplies matrices slowly, so `play/products.py` does it there with
`play/products.c`, built into `play/products.wasm`. Its docstring has the command that builds it.

## The rules in C

`engine.c` repeats the rules of `game.py` for many matches at once, and works out what the networks
are shown of a position: every base's next seconds, the units landing on it, what a capture takes, and
how far the nearest rival is. `engine.py` compiles it on first use, so it needs a C compiler (`cc`):
Linux usually has one, and on a Mac `xcode-select --install` adds it. A change to the rules has to be
made in both; `tests/test_engine.py` fails until it is.

## Networks that answer for every player at once

Such a network looks at the board once for all players, and then gives each of them a list of orders,
one for each of the next ticks. `looks.py` describes what it reads and gives back. No bot plays one yet.
All of them share the rest:

- `models/orders.py` draws the orders, by one rule: a list takes a route at most once, no more units
  than the base has left, and ends at the first wait. It also measures how likely given orders were.
- `play/order_agent.py` plays the network in a match. It always uses the network's numpy copy, and
  `engine.c` for the inputs.
- `training/all_seats.py` trains the network by playing itself in every seat, or copying a teacher first,
  and `ml evaluate` plays the files it saves like any other checkpoint. (`ml compare` rates only runs of
  the two older trainers.)

```bash
.venv/bin/python -m ml train all_seats --run first --model NAME --updates 2000 --ramp 1:5:1 401:5:2 801:5:5
.venv/bin/python -m ml evaluate --candidate "network:ml/runs/first/latest.pt?temperature=0.2" --opponents beast_ai
```

`NAME` is the network's folder. Its matches never stop: where one ends, another begins, and after every
128 looks at each of 1,024 of them the network learns. The ramp starts with one order after each look
(every 5 ticks), allows two from update 401 on and five from 801 on. A run saves the running average of
its weights, which is also what plays. A network also learns to foresee who holds each base 30 s later,
which takes recordings longer than that: one that looks every tick wants `--matches 256 --looks 512`. The
metrics count the seconds of playing and learning, so `--updates 1 --evaluation-maps 0` measures the
speed of a machine.

A network that looks at every tick can start as a copy of a player, and any network can meet other players
and other maps:

```bash
.venv/bin/python -m ml train all_seats --run copy --model NAME --teacher network:checkpoints/beast_ai.pt \
    --matches 256 --looks 512 --players 2 --updates 30 --averaged-updates 5
.venv/bin/python -m ml train all_seats --run second --init ml/runs/copy/latest.pt \
    --matches 256 --looks 512 --value-only-updates 15 --hold-weight 3 \
    --opponents self self self "earlier model" beast_ai \
    --other-maps '{"min_bases_per_side": 6, "max_bases_per_side": 11, "wedges": 10, "time_limit": 600}'
```

The first run plays Apex in every seat, drawing by its own odds (as `beast_ai` it plays its likelier moves
more often), and learns its orders. The second goes on from there. In one match of five the network plays one
seat and an earlier version of it all others, and in another one Apex does. One match in ten is on a large
map. In the first 15 updates only the value and the network's other lessons are learned, because so far they
know nothing but Apex's matches.

A network is a folder, `networks/<name>/`, listed in `tests/test_networks.py`: the test it has to
pass. `tests/example_network.py` is the smallest one, to start from. Two others have not been trained yet:

- `networks/tempo/` looks every half second and then gives each player up to five orders.
- `networks/relay/` looks on every tick, and its bases hear only from their neighbours along the routes.

## Rules the code keeps

- Input features and amount options are only ever added, at the end of their lists. A
  checkpoint carries the lists it was trained with, and loading refuses one whose lists
  have changed in any other way.
- Generated maps seat any number of players (`generate_map(seed, players=3, wedges=4)`: a
  round map of four identical wedges, three of them seated). Two-player maps are the same
  for every seed as they always were, so earlier runs and measurements stay comparable.
- Generated maps from seed 900,000 on are for measuring; trainers draw their maps below it.
  Trainers check their progress on the first few (so `evaluate --skip-generated 30` judges
  on maps none of them has looked at), and `compare` plays from 900,300 on.
- A checkpoint records the send limit (`--min-send-gap`) its run trained under. Instinct and
  `compare` play it under that limit.

## Players

Wherever a player is named (evaluate, compare, a trainer's opponents, `ml beast`), it can be
(`play/players.py` reads them):

| Name | Player |
|---|---|
| `strategic_ai` | an AI file in `ais/` |
| `ml/runs/x/best.pt` | a checkpoint, drawing its moves by its own odds |
| `untrained`, `untrained:7` | a network with random weights (from seed 7) |
| `network:PATH?temperature=0.2` | a checkpoint drawing at that temperature (lower: its likelier moves more often); Apex is `network:checkpoints/beast_ai.pt?temperature=0.2` |

## Commands

| Command | What it does | Example |
|---|---|---|
| `train` | Train a network: `imitation`, `selfplay` or `all_seats` | `-m ml train selfplay --run demo --init random` |
| `tensorboard` | Training curves in TensorBoard, in the browser: several runs in one chart, smoothing, log scale, x-axis by round or hours (reads the runs' logs only) | `-m ml tensorboard --run free_scratch --run free_old_entropy` |
| `evaluate` | Play a player against opponents on fresh maps (`--players 2 3 4`: with more players too, the opponent in every other seat) | `-m ml evaluate --candidate ml/runs/latest.pt --skip-generated 30` |
| `compare` | Rate the saved rounds of several runs on one scale (live board while it plays) | `-m ml compare --name a_vs_b --run "a/seed 0=ml/runs/a" --run "b/seed 0=ml/runs/b" --rounds 0 50 100` |
| `beast` | Show or change who Beast AI (Apex, our strongest player) is | `-m ml beast set "network:..." --why "..."` |
| `rollout` | Play many games at once, report speed | `-m ml rollout --seats untrained strategic_ai --games 64` |
| `checkpoint` | Create or inspect a checkpoint (`--set amounts=free feature_set=v2`: free amounts, the v2 inputs) | `-m ml checkpoint new ml/runs/x.pt --set width=128 layers=8` |
| `maps` | Browse generated maps | `-m ml maps` |

## Layout

Dependencies point downwards only:

```
encoding/, map_generator/   what the network sees and can do, the maps it plays on
engine.py, engine.c         the rules for many matches at once, and their forecasts
looks.py                    what a network that answers for every player at once reads and gives back
models/                     the playing network and its checkpoints
networks/                   the networks that answer for every player at once
play/                       networks as players: names, agents (PyTorch and numpy), rollouts, inference, Beast
training/                   trainers (imitation, selfplay, all_seats), what they share, and their charts
evaluation/                 evaluate and compare
tests/                      one test file per module
runs/                       one folder per run (settings, metrics, every 50th round); git ignores it
```

## Tests

```bash
python -m pytest -q ml/tests   # as CI runs them
```
