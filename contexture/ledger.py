"""Provenance record: a description of the session's AnnData/MuData objects appended to
the `execute_python` result.

On each call it reports what changed: structure, matrix dtype, storage format and value
domain (sign and integrality, from a subsample), and the whole-column distribution of
each obs/var annotation column. It states facts only, never whether a value is correct,
and reports no distribution statistics of a matrix.
"""

# -- tunables ------------------------------------------------------------------
_MAX_LINES = 10                          # change lines shown per object; the rest are counted
_RULE = "=" * 72

_DOMAIN_ROWS = 1000                      # rows sampled for the domain probe
_DOMAIN_VALS = 200_000                   # cap on sparse stored values inspected

_MAX_CATS = 12                           # categories listed in full; above this, only the
                                         # level count and the largest level are shown

# -- per-run state (reset by tools.configure) ----------------------------------
_prev: dict[str, dict[str, str]] = {}   # var name -> {path -> descriptor}
_origin: dict[str, int] = {}            # path -> turn it was last set
_turn: int = 0
_legend_shown: bool = False             # the legend prints once per run

# Printed once, in the first [STATE] block, so the block explains its own notation.
_LEGEND = (
    "matrix descriptors read: <dtype> [sign,integrality], sampled from up to "
    f"{_DOMAIN_ROWS} rows (sparse: stored values).\n"
    "  neg/non-neg = whether any sampled value is negative;  int/frac = whether all "
    "sampled values are whole numbers.\n"
    "obs/var column descriptors read: <dtype> then the whole column's distribution — "
    f"a category table as percentages (bare level count above {_MAX_CATS} levels), or "
    "min/q1/med/q3/max plus mean and sd for a numeric column."
)


def reset() -> None:
    """Drop all per-run state. Called by tools.configure()."""
    global _prev, _origin, _turn, _legend_shown
    _prev = {}
    _origin = {}
    _turn = 0
    _legend_shown = False


# -- duck-typed detection (no anndata/mudata import) ---------------------------
# Classes are excluded: `hasattr` also holds for an imported class such as AnnData
# (its attributes are descriptors), and fingerprinting a class raises.

def _is_instance_like(o) -> bool:
    """Reject classes; only instances carry data."""
    return not isinstance(o, type)


def _is_mudata(o) -> bool:
    return (_is_instance_like(o)
            and hasattr(o, "mod") and hasattr(o, "obs") and hasattr(o, "update"))


def _is_anndata(o) -> bool:
    return (_is_instance_like(o)
            and hasattr(o, "obs") and hasattr(o, "var") and hasattr(o, "layers")
            and hasattr(o, "obsm") and not hasattr(o, "mod"))


# -- descriptors ---------------------------------------------------------------

def _domain(X) -> str:
    """Sign and integrality of a matrix's values, from a subsample; never raises.

    Sparse matrices are probed through their stored values, since implicit zeros carry
    no sign or fractional information.
    """
    try:
        import numpy as np

        if hasattr(X, "nnz"):                       # sparse: stored values only
            data = X.data
            vals = np.asarray(data[:_DOMAIN_VALS] if data.shape[0] > _DOMAIN_VALS else data)
        else:
            vals = np.asarray(X[:_DOMAIN_ROWS]).ravel()

        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return ""

        has_neg = bool((vals < 0).any())
        is_int = bool(np.all(vals == np.rint(vals)))
        return f"[{'neg' if has_neg else 'non-neg'},{'int' if is_int else 'frac'}]"
    except Exception:
        return ""


def _mat_desc(X) -> str:
    if X is None:
        return "None"
    dt = getattr(X, "dtype", "?")
    # Storage format is reported because per-column work on a wide csr matrix is much
    # slower than on csc.
    fmt = getattr(X, "format", "")            # scipy: 'csr' / 'csc' / 'coo' / ...
    if hasattr(X, "nnz"):
        base = f"{dt} sparse[{fmt}]" if fmt else f"{dt} sparse"
    else:
        base = f"{dt}"
    dom = _domain(X)
    return f"{base} {dom}" if dom else base


def _arr_desc(a) -> str:
    shape = tuple(getattr(a, "shape", ()))
    dt = getattr(a, "dtype", "?")
    return f"{shape} {dt}"


def _col_desc(s) -> str:
    """dtype plus the whole column's distribution; never raises.

    Categorical, boolean or object columns give a category table as percentages; numeric
    columns give min, quartiles, max, mean and sd. On error, falls back to the bare dtype.
    """
    dt = str(getattr(s, "dtype", "?"))
    try:
        import numpy as np
        import pandas as pd

        n = len(s)
        if n == 0:
            return dt

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64", copy=False)
            v = v[np.isfinite(v)]
            if v.size == 0:
                return f"{dt} all-NaN"
            q = np.quantile(v, [0.0, 0.25, 0.5, 0.75, 1.0])
            nan = n - v.size
            out = ("%s min %.4g q1 %.4g med %.4g q3 %.4g max %.4g | mean %.4g sd %.4g"
                   % (dt, q[0], q[1], q[2], q[3], q[4], v.mean(), v.std()))
            return out + (f" | {nan} NaN" if nan else "")

        # categorical / bool / object -> category table
        vc = s.value_counts(dropna=False)
        k = len(vc)
        if k > _MAX_CATS:
            top = vc.iloc[0]
            return (f"{dt} {k} levels | largest '{vc.index[0]}' "
                    f"{100.0 * top / n:.1f}%")
        parts = [f"{lab}={100.0 * cnt / n:.1f}%" for lab, cnt in vc.items()]
        return f"{dt} {k} levels | " + " ".join(parts)
    except Exception:
        return dt


def _ann_paths(ad, prefix: str) -> dict[str, str]:
    """Flatten one AnnData to {path -> descriptor}."""
    out: dict[str, str] = {prefix: f"{ad.n_obs} x {ad.n_vars}"}
    out[f"{prefix}.X"] = _mat_desc(ad.X)
    for k in list(ad.layers):
        out[f"{prefix}.layers['{k}']"] = _mat_desc(ad.layers[k])
    for k in list(ad.obsm):
        out[f"{prefix}.obsm['{k}']"] = _arr_desc(ad.obsm[k])
    for k in list(getattr(ad, "obsp", {})):
        out[f"{prefix}.obsp['{k}']"] = _arr_desc(ad.obsp[k])
    for k in ad.obs.columns:
        out[f"{prefix}.obs['{k}']"] = _col_desc(ad.obs[k])
    for k in ad.var.columns:
        out[f"{prefix}.var['{k}']"] = _col_desc(ad.var[k])
    for k in list(ad.uns):
        out[f"{prefix}.uns['{k}']"] = type(ad.uns[k]).__name__
    return out


def _obj_paths(obj, name: str) -> dict[str, str]:
    """Flatten an AnnData or MuData (all modalities) to {path -> descriptor}."""
    if _is_mudata(obj):
        out: dict[str, str] = {name: f"MuData {obj.n_obs} obs, mods {list(obj.mod)}"}
        for m in list(obj.mod):
            out.update(_ann_paths(obj.mod[m], f"{name}.{m}"))
        for k in list(obj.obsm):
            out[f"{name}.obsm['{k}']"] = _arr_desc(obj.obsm[k])
        for k in obj.obs.columns:
            out[f"{name}.obs['{k}']"] = _col_desc(obj.obs[k])
        for k in list(obj.uns):
            out[f"{name}.uns['{k}']"] = type(obj.uns[k]).__name__
        return out
    return _ann_paths(obj, name)


# -- scanning ------------------------------------------------------------------

def _scan(ns: dict) -> tuple[dict[str, dict[str, str]], list[str]]:
    """{var name -> paths} for every AnnData/MuData in the namespace, plus errors.

    MuData is scanned first and its modalities are marked covered, so
    `rna = mdata['rna']` is not reported twice under two names.
    """
    found: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    covered: set[int] = set()

    items = [(k, v) for k, v in ns.items() if not k.startswith("_")]

    for name, obj in items:
        if not _is_mudata(obj):
            continue
        try:
            found[name] = _obj_paths(obj, name)
            covered.add(id(obj))
            for m in list(obj.mod):
                covered.add(id(obj.mod[m]))
        except Exception as e:                      # reported in the block, not swallowed
            errors.append(f"{name}: {type(e).__name__}: {e}")

    for name, obj in items:
        if not _is_anndata(obj) or id(obj) in covered:
            continue
        try:
            found[name] = _obj_paths(obj, name)
            covered.add(id(obj))
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")

    return found, errors


# -- rendering -----------------------------------------------------------------

def _first_seen_block(name: str, paths: dict[str, str]) -> list[str]:
    """A compact structure summary the first time an object appears: one line per
    modality rather than one line per slot."""
    lines = [f"{name}  first seen — {paths[name]}"]
    mods: dict[str, list[str]] = {}
    for p in paths:
        parts = p[len(name) + 1:].split(".", 1)
        if len(parts) == 2 and "[" not in parts[0]:
            mods.setdefault(parts[0], []).append(p)

    def _slots(prefix: str) -> str:
        def keys(kind):
            pre = f"{prefix}.{kind}['"
            return [p[len(pre):-2] for p in paths if p.startswith(pre)]
        out = []
        if f"{prefix}.X" in paths:
            out.append(f"X {paths[f'{prefix}.X']}")
        for kind in ("layers", "obsm", "obs", "var", "uns"):
            k = keys(kind)
            if k:
                out.append(f"{kind}[{','.join(k)}]")
        return "  ".join(out)

    if mods:
        for m, _ in mods.items():
            lines.append(f"  {m:<6} {paths.get(f'{name}.{m}', '')}   {_slots(f'{name}.{m}')}")
    else:
        lines.append(f"  {_slots(name)}")
    return lines


def observe(ns: dict) -> str:
    """Fingerprint the namespace, diff it against the last turn and render the changes.
    Returns "" when nothing changed."""
    global _prev, _turn, _legend_shown
    _turn += 1

    try:
        found, errors = _scan(ns)
    except Exception as e:                          # a broken ledger must be visible
        return f"{_RULE}\n[STATE] turn {_turn} — ledger failed: {type(e).__name__}: {e}\n{_RULE}"

    body: list[str] = []

    for name, paths in found.items():
        if name not in _prev:
            body += _first_seen_block(name, paths)
            for p in paths:
                _origin[p] = _turn
            continue

        old, changes = _prev[name], []
        for p, d in paths.items():
            if p not in old:
                changes.append(f"  + {p} {d}")
                _origin[p] = _turn
            elif old[p] != d:
                changes.append(f"  ~ {p} {d}  (was {old[p]})")
                _origin[p] = _turn
        for p in old:
            if p not in paths:
                changes.append(f"  - {p} removed")
                _origin.pop(p, None)

        if changes:
            body.append(f"{name}: {paths[name]}")
            body += changes[:_MAX_LINES]
            if len(changes) > _MAX_LINES:
                body.append(f"  … and {len(changes) - _MAX_LINES} more changes")

    for name in list(_prev):
        if name not in found:
            body.append(f"{name}: no longer in the session")

    if errors:
        body += [f"  ! could not read {e}" for e in errors]

    _prev = found

    if not body:
        return ""

    head = [_RULE, f"[STATE] turn {_turn}"]
    if not _legend_shown:
        head.append(_LEGEND)
        _legend_shown = True
    return "\n".join([*head, *body, _RULE])
