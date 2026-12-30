"""Relay: sums along routes, and a token for every player.

Bases describe themselves from the side of whoever holds them, so no input says "me" and one look serves
every player. In each layer a base hears only from the bases it shares a route with, and everything
further away reaches it through its holder's token. What it works out about a place therefore doesn't
depend on how large the rest of the map is.

The design and the reasons for it: https://claude.ai/artifact/B92ETfAHWFp9nLAbBUG8E1

inputs.py makes the tables it reads, network.py is the network that trains, and numpy_network.py the copy
that plays without PyTorch.
"""

TICKS, ORDERS = 1, 1  # it looks on every tick, for one order
LAYERS = 8
