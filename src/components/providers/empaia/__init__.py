"""Components that offer a pipeline as an EMPAIA app.

- converters/: turn an EMPAIA input type into a run input;
- publishers/: carry a stored output into EMPAIA as an output type.

The EAD type declared in the catalog picks one; see
`model_service.providers.empaia.section.lookup`.
They reach the job through `components.EmpaiaJobGateway`, which the EMPAIA
provider's gateway satisfies, so they import nothing from `model_service`.
"""
