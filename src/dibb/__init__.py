from dibb.dibb import DiBB


options = defaults = DiBB.defaults  # Syntactic sugar


# Classic fmin interface (just for compatibility)
def fmin(fit_fn, init_ind, ngens=None, nevals=None, trg_fit=None):
    stopping_conditions = {}
    if ngens is not None:
        stopping_conditions["ngens"] = ngens
    if nevals is not None:
        stopping_conditions["nevals"] = nevals
    if trg_fit is not None:
        stopping_conditions["trg_fit"] = trg_fit

    # If no stopping conditions are given, it is up to the optimizer to decide when to stop.
    stopping_conditions = stopping_conditions or None

    dibb = DiBB(
        init_ind,
        fit_fn=fit_fn,
        print_interval=0.5,
        print_fn=lambda dibb: print(dibb.best_fit),
        stopping_conditions=stopping_conditions,
    )
    dibb = dibb.optimize()
    return (dibb.best_ind, dibb)
