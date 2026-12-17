"""HTTP pieces every route shares, the public API's and the providers': auth and the error envelope.

- auth.py: `Access`, who may call a route and do what.
- errors.py: the `{code, message, retryable}` envelope and `http_error`.
- contribution.py: what a provider adds to the control plane (adapter,
  routes, background work).

The control plane installs the handlers that answer scheduler errors in this
envelope (control_plane/http/handlers.py), so routes let them propagate.
"""
