"""The composition roots: the only modules that name the providers.

Each process has its own, so the pipeline runner never loads control-plane
code:

- control_plane.py: `app`, what uvicorn runs: the control plane with every
  provider's contribution.
- pipeline_runner.py: `app`, the Serve application the chart deploys: the
  runner with every provider's input access.
- catalog.py: `SECTIONS`, every provider's `providers:` section, and
  `load_catalog` with them, for the control plane, the docs generator, tools and
  tests. The runner needs none: a resolved document holds no `providers:`.

A new provider adds a `control_plane` and a `runner` module under
`providers/<name>/` and is wired into both roots here, and its section, if
it offers pipelines, into catalog.py.
"""
