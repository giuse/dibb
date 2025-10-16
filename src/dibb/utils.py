import inspect

import ray


def make_ray_remote(fit_fn):
    """
    Wraps various callable types into a Ray remote function or actor.

    Supports:
    1) Regular Python functions          → Ray task
    2) String expressions returning a fn → evaluated, then Ray task
    3) Callable instances (__call__)     → wrapped and Ray task
    4) Classes                           → Ray actor (instantiate with .remote())
    """
    # --- String expression ---
    if isinstance(fit_fn, str):
        fit_fn = eval(fit_fn)

    # --- Class (Ray actor) ---
    # Needs to be checked before the callable instance case, because classes
    # are also callable in Python.
    if inspect.isclass(fit_fn):
        return ray.remote(fit_fn)

    # --- Function ---
    if inspect.isfunction(fit_fn):
        return ray.remote(fit_fn)

    # --- Callable instance ---
    if callable(fit_fn):

        def wrapper(*args, **kwargs):
            return fit_fn(*args, **kwargs)

        return ray.remote(wrapper)

    raise TypeError(f"Unsupported fit_fn type: {type(fit_fn)}")
