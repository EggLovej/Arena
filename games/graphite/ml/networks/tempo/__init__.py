"""Tempo: a look every half second, then up to five orders for each player, each scored after the ones before.

A transformer describes the whole board once, for everybody: a token per base and a token per player.
Only a small scorer runs again for every order, with what the earlier ones changed. The design and the
reasons for it: https://claude.ai/artifact/J7jzBFFbDpaqGcynvqjorP

``inputs.py`` has the tables it reads and its settings, ``network.py`` the network that trains, and
``numpy_network.py`` the copy that plays, which needs no PyTorch.
"""
