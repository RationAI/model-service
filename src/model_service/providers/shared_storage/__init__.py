"""The shared-storage provider: callers name files on shared storage and read results there.

- control_plane.py: the scheduler adapter, for the composition root.
- runner.py: shared-storage input access, for the composition root.
- adapter.py: admission and finish.
- access.py: paths below the allowed roots and the attempts directory.
"""
