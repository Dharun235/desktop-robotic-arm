"""The arm as a dora-rs dataflow, viewed in Rerun (`dataflow/tabletop.yml`).

Nodes: `arm` (the simulated arm and pipeline), `viewer` (Rerun), `say` (send a command from
a terminal). `messages` defines what flows between them. Nodes are transport only; the
robotics lives in `desktop_arm`.
"""
