"""Where run inputs come from and results go: shared storage and EMPAIA.

A provider imports contracts/, http/ and catalog/, never the control plane or
the pipeline runner. It exposes two modules that the composition roots
(model_service/composition/) wire in:

- `control_plane`: its scheduler adapter (contracts.provider.ProviderAdapter),
  routes and background work;
- `runner`: its input access by kind (contracts.input_access).

- shared_storage/: shared-storage inputs and outputs.
- empaia/: jobs from EMPAIA's Job Execution Service.
"""
