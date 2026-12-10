import numpy as np
import itertools
from copy import deepcopy
from time import perf_counter
from scipy.sparse import issparse
from GENetLib.fda_func import fd
from GENetLib.plot_gene import plot_fd
from GENetLib.fda_func import create_bspline_basis

from BiFuncLib.sas_main_func import (
    sasfclust_init,
    loglik,
    get_msdrule,
    get_zero,
    sasfclust_Mstep,
    sasfclust_Estep,
    classify,
    _sas_prepare_data,
)


def _sas_copy_init_state(state, data, grid, G, q):
    """Validate and copy a complete numeric initialization fixture."""
    state = deepcopy(state)
    if G < 1 or q < 1:
        raise ValueError("init_state requires positive G and q")
    N = len(np.unique(data["curve"]))
    rows = q if G == 1 else q * G * (G - 1) // 2
    expected = {
        "S": (len(data["x"]), q),
        "FullS": (len(grid), q),
        "W": (q, q),
        "AW_vec": (rows,),
        "P_tot": (rows, G * q),
    }
    for name, shape in expected.items():
        if name not in state or np.shape(state[name]) != shape:
            raise ValueError(f"init_state[{name!r}] must have shape {shape}")
        values = (
            state[name].data
            if issparse(state[name])
            else np.asarray(state[name])
        )
        if not np.isfinite(values).all():
            raise ValueError(f"init_state[{name!r}] must be finite")
    for name, shape in {"mu": (G, q), "Gamma": (q, q), "pi": (G,)}.items():
        if np.shape(state.get("parameters", {}).get(name)) != shape:
            raise ValueError(
                f"init_state parameters[{name!r}] must have shape {shape}"
            )
        if not np.isfinite(state["parameters"][name]).all():
            raise ValueError(f"init_state parameters[{name!r}] must be finite")
    for name, shape in {
        "gamma": (N, G, q),
        "piigivej": (N, G),
        "gprod": (q, N * q),
        "gcov": (q, N * q),
    }.items():
        if np.shape(state.get("vars", {}).get(name)) != shape:
            raise ValueError(
                f"init_state vars[{name!r}] must have shape {shape}"
            )
        if not np.isfinite(state["vars"][name]).all():
            raise ValueError(f"init_state vars[{name!r}] must be finite")
    sigma = np.asarray(state["parameters"].get("sigma"))
    pi = np.asarray(state["parameters"]["pi"])
    if np.any(pi < 0) or not np.isclose(pi.sum(), 1, rtol=1e-10, atol=1e-12):
        raise ValueError("init_state pi must be nonnegative and sum to one")
    posterior = np.asarray(state["vars"]["piigivej"])
    if np.any(posterior < 0) or not np.allclose(
        posterior.sum(axis=1), 1, rtol=1e-10, atol=1e-12
    ):
        raise ValueError(
            "init_state posterior must be nonnegative with row sums one"
        )
    covariance = np.asarray(state["parameters"]["Gamma"])
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12):
        raise ValueError(
            "init_state Gamma must be symmetric positive semidefinite"
        )
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues.min() < -1e-12 * max(1, np.abs(eigenvalues).max()):
        raise ValueError(
            "init_state Gamma must be symmetric positive semidefinite"
        )
    if sigma.size != 1 or not np.isfinite(sigma).all() or sigma.item() <= 0:
        raise ValueError("init_state sigma must be a positive scalar")
    if not np.array_equal(state["S"], state["FullS"][data["timeindex"] - 1]):
        raise ValueError(
            "init_state S must match FullS and the input time indices"
        )
    if "basis" not in state:
        raise ValueError("init_state must include its basis object")
    return state


def _sas_fold_groups(N, K_fold, permutation):
    """R cut(seq_len(N), breaks=K_fold), using zero-based positions."""
    boundaries = np.linspace(0, N - 1, K_fold + 1)[1:-1]
    group = np.searchsorted(boundaries, np.arange(N), side="left")
    return [permutation[group == k] for k in range(K_fold)]


def _sas_validate_fold_plan(fold_plan, N, K_fold):
    if fold_plan is None:
        return None
    if len(fold_plan) != K_fold:
        raise ValueError("fold_plan must contain K_fold test-index groups")
    groups = []
    for group in fold_plan:
        values = np.asarray(group)
        if (
            values.ndim != 1
            or not len(values)
            or not np.all(values == np.floor(values))
        ):
            raise ValueError(
                "Each fold must contain nonempty integer positions"
            )
        groups.append(values.astype(int))
    positions = np.concatenate(groups)
    if not np.array_equal(np.sort(positions), np.arange(N)):
        raise ValueError(
            "fold_plan must partition every zero-based curve position once"
        )
    return groups


def _sas_subset_curves(X, timeindex, curve, positions):
    groups = [np.flatnonzero(curve == position + 1) for position in positions]
    indices = np.concatenate(groups)
    return (
        X[indices],
        timeindex[indices],
        np.concatenate(
            [np.full(len(group), i + 1) for i, group in enumerate(groups)]
        ),
    )


def sas_bifunc(
    X=None,
    timeindex=None,
    curve=None,
    grid=None,
    q=30,
    par_LQA=None,
    lambda_l=1e1,
    lambda_s=1e1,
    G=2,
    tol=1e-7,
    maxit=50,
    plot=False,
    trace=False,
    init="kmeans",
    varcon="diagonal",
    lambda_s_ini=None,
    *,
    init_state=None,
    init_labels=None,
):
    """Fit SAS; optional fixed initialization supports cross-language checks.

    ``init_labels`` follows input curve order, contains all G groups and may be
    zero- or one-based. ``init_state`` is a complete initialization dictionary
    (S/FullS/W/AW_vec/P_tot/basis/parameters/vars) and bypasses initialization.
    It is copied before fitting. The two options are mutually exclusive.
    """
    fit_started = perf_counter()
    # Check parameters
    if par_LQA is None:
        par_LQA = {"eps_diff": 1e-6, "MAX_iter_LQA": 200, "eps_LQA": 1e-5}
    der = 2
    gamma_ada = 1
    CK = 0
    hard = False
    perc_rankpapp = None
    pert = None
    G = int(G)
    if init_state is not None and init_labels is not None:
        raise ValueError("Choose init_state or init_labels, not both")
    if G == 1:
        lambda_l = 0
    # Process input data format
    if X is None:
        raise ValueError("No data provided")
    data, grid = _sas_prepare_data(X, timeindex, curve, grid)

    # Initialize parameters
    init_started = perf_counter()
    initfit = (
        _sas_copy_init_state(init_state, data, grid, G, q)
        if init_state is not None
        else sasfclust_init(
            data=data,
            pert=pert,
            grid=grid,
            q=q,
            G=G,
            der=der,
            gamma_ada=gamma_ada,
            lambda_s_ini=lambda_s_ini,
            init=init,
            varcon=varcon,
            init_labels=init_labels,
        )
    )
    initialization_seconds = perf_counter() - init_started
    solver_started = perf_counter()
    parameters = initfit["parameters"]
    vars_ = initfit["vars"]
    S = initfit["S"]
    FullS = initfit["FullS"]
    W = initfit["W"]
    AW_vec = initfit["AW_vec"]
    P_tot = initfit["P_tot"]
    basis = initfit["basis"]
    sigma_new = parameters["sigma"]
    ind = 1
    if plot:
        basis = create_bspline_basis((grid[0], grid[-1]), nbasis=q)
        mean_fd = fd(parameters["mu"].T, basis)
        plot_fd(mean_fd, ylab="Cluster Mean")
    lk_old = 0
    lk_temp = loglik(
        parameters=parameters,
        data=data,
        vars_=vars_,
        FullS=FullS,
        W=W,
        AW_vec=AW_vec,
        P_tot=P_tot,
        lambda_s=lambda_s,
        lambda_l=lambda_l,
    )
    if trace:
        print(
            f"Iteration 0: Sigma = {sigma_new} loglk = {lk_temp[0]} ploglk = {lk_temp[1]}"
        )
    lk_new = lk_temp[1]

    # EM loop for updating parameters
    while abs(lk_old - lk_new) > tol and (ind <= maxit):
        parameters = sasfclust_Mstep(
            parameters,
            data,
            vars_,
            S,
            tol,
            hard,
            lambda_s,
            lambda_l,
            W,
            AW_vec,
            P_tot,
            par_LQA,
            CK,
            perc_rankpapp,
            varcon=varcon,
        )
        vars_ = sasfclust_Estep(parameters, data, vars_, S, hard)
        lk_old = lk_new
        lk_i = loglik(
            parameters=parameters,
            data=data,
            vars_=vars_,
            FullS=FullS,
            W=W,
            AW_vec=AW_vec,
            P_tot=P_tot,
            lambda_s=lambda_s,
            lambda_l=lambda_l,
        )
        lk_new = -lk_i[1]
        sigma_new = parameters["sigma"]
        if trace:
            print(
                f"Iteration {ind}: Sigma = {sigma_new} loglk = {lk_i[0]} ploglk = {lk_i[1]}"
            )
        if plot:
            basis = create_bspline_basis((grid[0], grid[-1]), nbasis=q)
            mean_fd = fd(parameters["mu"].T, basis)
            plot_fd(mean_fd, ylab="Cluster Mean")
        ind += 1

    # Return results
    solver_seconds = perf_counter() - solver_started
    postprocess_started = perf_counter()
    mod = {
        "data": data,
        "parameters": parameters,
        "vars": vars_,
        "FullS": FullS,
        "grid": grid,
        "W": W,
        "AW_vec": AW_vec,
        "P_tot": P_tot,
        "lambda_s": lambda_s,
        "lambda_l": lambda_l,
    }
    mean_fd = fd(parameters["mu"].T, basis)
    clus = classify(mod)
    out = {
        "mod": mod,
        "mean_fd": mean_fd,
        "clus": clus,
        "timings": {
            "initialization_seconds": initialization_seconds,
            "solver_seconds": solver_seconds,
            "postprocess_seconds": perf_counter() - postprocess_started,
            "total_seconds": perf_counter() - fit_started,
        },
        "initialization_source": (
            "state"
            if init_state is not None
            else ("labels" if init_labels is not None else init)
        ),
    }
    return out


# Cross-validation for parameter selection
def sas_bifunc_cv(
    X=None,
    timeindex=None,
    curve=None,
    grid=None,
    q=30,
    lambda_l_seq=None,
    lambda_s_seq=None,
    G_seq=None,
    tol=1e-7,
    maxit=50,
    par_LQA=None,
    plot=False,
    trace=False,
    init="kmeans",
    varcon="diagonal",
    lambda_s_ini=None,
    K_fold=5,
    X_test=None,
    grid_test=None,
    m1=1,
    m2=0,
    m3=1,
    *,
    fold_plan=None,
):
    """Select SAS parameters; fold_plan optionally fixes zero-based test groups.

    A supplied plan is reused for every candidate. Without one, a new native
    random permutation is drawn per candidate, following the original R flow.
    """
    cv_started = perf_counter()
    fit_timings = []
    if lambda_l_seq is None:
        lambda_l_seq = 10.0 ** np.arange(-1, 3)
    if lambda_s_seq is None:
        lambda_s_seq = 10.0 ** np.arange(-5, -2)
    if G_seq is None:
        G_seq = [2]
    if X is None:
        raise ValueError("No data provided")
    X = np.asarray(X, dtype=float)
    if np.ndim(X) == 2:
        N = X.shape[1]
        if grid is None:
            grid = np.linspace(0, 1, X.shape[0])
    elif np.ndim(X) == 1:
        if grid is None:
            raise ValueError(
                "For irregularly sampled functional data, grid must be provided"
            )
        if timeindex is None:
            raise ValueError(
                "For irregularly sampled functional data, timeindex must be provided"
            )
        if curve is None:
            raise ValueError(
                "For irregularly sampled functional data, curve must be provided"
            )
        if np.max(timeindex) > len(grid):
            raise ValueError("Length of grid is wrong!")
        canonical, grid = _sas_prepare_data(X, timeindex, curve, grid)
        X, timeindex, curve = (
            canonical["x"],
            canonical["timeindex"],
            canonical["curve"],
        )
        N = len(np.unique(curve))
    else:
        raise ValueError("No data provided")
    fixed_folds = None
    if X_test is None:
        if int(K_fold) != K_fold or not 2 <= K_fold <= N:
            raise ValueError(
                "K_fold must be an integer between 2 and the number of curves"
            )
        K_fold = int(K_fold)
        fixed_folds = _sas_validate_fold_plan(fold_plan, N, K_fold)
    elif fold_plan is not None:
        raise ValueError("fold_plan is only used when X_test is omitted")
    # Generate parameter combinations
    comb_list = []
    G_seq_list = list(G_seq) if hasattr(G_seq, "__iter__") else [G_seq]
    for ll, ls, g in itertools.product(lambda_l_seq, lambda_s_seq, G_seq_list):
        comb_list.append((g, ls, ll))
    # K-fold CV or train-test split
    if X_test is None:

        def parr_fun(ii):
            G_i, lambda_s_i, lambda_l_i = comb_list[ii]
            if fixed_folds is None:
                ran_seq = np.random.permutation(np.arange(N))
                split_vec = _sas_fold_groups(N, K_fold, ran_seq)
            else:
                split_vec = fixed_folds
            l_list = []
            zeros_list = []
            for lll in range(K_fold):
                train_indices = np.concatenate(
                    [split_vec[j] for j in range(K_fold) if j != lll]
                )
                test_indices = split_vec[lll]
                grid_fold = grid
                if np.ndim(X) == 2:
                    X_fold = X[:, train_indices]
                    timeindex_fold = None
                    curve_fold = None
                elif np.ndim(X) == 1:
                    X_fold, timeindex_fold, curve_fold = _sas_subset_curves(
                        X, timeindex, curve, train_indices
                    )
                else:
                    raise ValueError("No data provided")
                grid_i = grid
                if np.ndim(X) == 2:
                    X_i = X[:, test_indices]
                    timeindex_i = None
                    curve_i = None
                elif np.ndim(X) == 1:
                    X_i, timeindex_i, curve_i = _sas_subset_curves(
                        X, timeindex, curve, test_indices
                    )
                else:
                    raise ValueError("No data provided")
                mod = sas_bifunc(
                    X=X_fold,
                    timeindex=timeindex_fold,
                    curve=curve_fold,
                    grid=grid_fold,
                    lambda_l=lambda_l_i,
                    lambda_s=lambda_s_i,
                    G=G_i,
                    maxit=maxit,
                    q=q,
                    init=init,
                    varcon=varcon,
                    tol=tol,
                    par_LQA=par_LQA,
                    plot=plot,
                    trace=trace,
                )
                fit_timings.append(mod.get("timings", {}))
                l_val = loglik(
                    parameters=mod["mod"]["parameters"],
                    X=X_i,
                    timeindex=timeindex_i,
                    curve=curve_i,
                    grid=grid_i,
                    vars_=mod["mod"]["vars"],
                    FullS=mod["mod"]["FullS"],
                    W=mod["mod"]["W"],
                    AW_vec=mod["mod"]["AW_vec"],
                    P_tot=mod["mod"]["P_tot"],
                )
                l_list.append(l_val)
                zeros_list.append(get_zero(mod["mod"]))
            mean_l = np.mean(l_list)
            sd_l = np.std(l_list, ddof=1) / np.sqrt(K_fold)
            zeros_mean = np.mean(zeros_list)
            return {"mean": mean_l, "sd": sd_l, "zeros": zeros_mean}

    else:
        if grid_test is None:
            grid_test = grid
        if not np.allclose(grid, grid_test):
            raise ValueError("Not equal grids between training and test set")

        def parr_fun(ii):
            G_i, lambda_s_i, lambda_l_i = comb_list[ii]
            mod = sas_bifunc(
                X=X,
                timeindex=timeindex,
                curve=curve,
                grid=grid,
                lambda_l=lambda_l_i,
                lambda_s=lambda_s_i,
                G=G_i,
                maxit=maxit,
                q=q,
                init=init,
                lambda_s_ini=lambda_s_ini,
                varcon=varcon,
                tol=tol,
                par_LQA=par_LQA,
                plot=plot,
                trace=trace,
            )
            fit_timings.append(mod.get("timings", {}))
            l_val = loglik(
                parameters=mod["mod"]["parameters"],
                X=X_test,
                grid=grid_test,
                vars_=mod["mod"]["vars"],
                FullS=mod["mod"]["FullS"],
                W=mod["mod"]["W"],
                AW_vec=mod["mod"]["AW_vec"],
                P_tot=mod["mod"]["P_tot"],
                lambda_s=mod["mod"].get("lambda_s"),
                lambda_l=mod["mod"].get("lambda_l"),
            )
            zeros_val = get_zero(mod["mod"])
            return {"mean": l_val[0], "sd": 0, "zeros": zeros_val}

    vec_par = [parr_fun(ii) for ii in range(len(comb_list))]
    CV = np.array([d["mean"] for d in vec_par])
    CV_sd = np.array([d["sd"] for d in vec_par])
    zeros_all = np.array([d["zeros"] for d in vec_par])
    ksdrule = get_msdrule(CV, CV_sd, comb_list, m1, m2, m3)
    G_opt = ksdrule[0]
    lambda_s_opt = ksdrule[1]
    lambda_l_opt = ksdrule[2]
    out = {
        "G_opt": G_opt,
        "lambda_l_opt": lambda_l_opt,
        "lambda_s_opt": lambda_s_opt,
        "comb_list": np.stack(comb_list, axis=0),
        "CV": CV,
        "CV_sd": CV_sd,
        "zeros": zeros_all,
        "ms": (m1, m2, m3),
    }
    if fixed_folds is not None:
        out["fold_plan"] = [group.copy() for group in fixed_folds]
    out["timings"] = {
        "cv_total_seconds": perf_counter() - cv_started,
        "fit_count": len(fit_timings),
        "fit_initialization_seconds": sum(
            t.get("initialization_seconds", 0) for t in fit_timings
        ),
        "fit_solver_seconds": sum(
            t.get("solver_seconds", 0) for t in fit_timings
        ),
        "fit_postprocess_seconds": sum(
            t.get("postprocess_seconds", 0) for t in fit_timings
        ),
    }
    return out
