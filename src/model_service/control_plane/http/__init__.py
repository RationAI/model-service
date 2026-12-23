"""The control plane's HTTP glue: error handlers and synchronous runs.

- handlers.py: answers the errors routes let propagate in the envelope of
  model_service/http/errors.py.
- synchronous.py: waits for a synchronous run and maps the runner's answer.
"""
