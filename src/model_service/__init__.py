"""RationAI model service: runs pathology models on Ray Serve behind one API.

This package is the plumbing. The components it runs (transforms, loaders,
runtimes, splits, gathers, outputs, EMPAIA converters and publishers) and the classes
they subclass are the top-level `components` package, next to this one.

One subpackage per process, plus what they share:

- control_plane/: the control plane: HTTP routes, the catalog read from the
  mounted ConfigMap, and the durable scheduler on PostgreSQL (control_plane/scheduler/), which calls the
  pipeline runner over HTTP. Raw tiles go straight to Ray Serve
  (`POST /<model-id>/`), not through the control plane.
- model_host/: the generic model host, one Serve app per model.
- pipeline_runner/: the pipeline runner, one Serve app for every pipeline.
- catalog/, registry/: catalog files and the scan that finds the components
  they name; every process loads them. The value types and their data formats
  are `components.value_types`.
- slides/: the team's slide reading and tissue detection, for the pipeline's tiling and mask transforms.
- providers/: where inputs come from and results go (shared storage, EMPAIA);
  each adds to the control plane and to the pipeline runner.
- composition/: the composition roots, what uvicorn and Serve import; the
  only modules that wire the providers into the processes.
- contracts/: data shapes processes hand each other (invocation, result,
  failures, the pipeline runner's HTTP format), and the scheduler and
  provider interfaces.
- http/: auth and the error envelope, for the control plane's and the
  providers' routes.
"""
