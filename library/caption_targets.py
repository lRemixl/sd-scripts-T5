"""Opt-in, resumable calibration of pre-dropout merged-caption selections."""
from collections import Counter
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace

from library import merged_caption_options as policy
from library.caption_target_cache import cache_lock, digest

VERSION = 1
FAMILIES = ("tags_only", "nlp_only", "mixed")
logger = logging.getLogger(__name__)


def family(mode):
    components = {part.strip() for part in mode.split("+")}
    tags = components & {"tags", "tags_sparse", "chars"}
    return "mixed" if tags and components-tags else "tags_only" if tags else "nlp_only"


def parse_targets(text, modes):
    targets = {}
    for part in text.split(","):
        if not part.strip():
            continue
        key, sep, value = part.strip().partition("=")
        key = "+".join(component.strip() for component in key.strip().split("+"))
        if not sep or key in targets:
            raise ValueError("Caption targets must use unique name=fraction entries")
        targets[key] = float(value)
    if not targets or any(not math.isfinite(v) or not 0 <= v <= 1 for v in targets.values()) or abs(sum(targets.values())-1) > 1e-8:
        raise ValueError("Caption target proportions must be finite fractions summing to 1")
    if set(targets) <= set(FAMILIES):
        targets = {key: targets.get(key, 0.) for key in FAMILIES}
        groups = [family(mode) for mode in modes]
    else:
        if set(targets) != set(modes):
            raise ValueError("Exact caption targets must name every positive-weight candidate mode/composite; do not mix mode and family targets")
        groups = list(modes)
    return targets, groups


def fit(patterns, modes, prior, targets, groups, tolerance):
    """Fit group multipliers; retain within-group candidate preferences."""
    import numpy as np
    from scipy.optimize import least_squares, linprog
    from scipy.sparse import coo_matrix
    from scipy.special import logsumexp
    keys = list(targets)
    counts = np.asarray(list(patterns.values()), dtype=float)
    counts /= counts.sum()
    availability = np.asarray(list(patterns), dtype=bool)
    group_index = np.array([keys.index(group) for group in groups])
    group_base = np.array([[sum(prior[j] for j, ok in enumerate(pattern) if ok and groups[j] == key)
                            for key in keys] for pattern in patterns])
    possible = group_base > 0
    floors = {key: float(counts[(possible.sum(axis=1) == 1) & possible[:, i]].sum()) for i, key in enumerate(keys)}
    ceilings = {key: float(counts[possible[:, i]].sum()) for i, key in enumerate(keys)}
    report = dict(targets=targets, floors=floors, ceilings=ceilings, tolerance=tolerance)
    # Aggregate availability by group before checking feasibility (at most seven
    # nonempty patterns for the three family targets).
    aggregated = Counter()
    for row, mass in zip(possible, counts):
        aggregated[tuple(row)] += mass
    edges = [(p, g) for p, row in enumerate(aggregated) for g, ok in enumerate(row) if ok]
    rows, columns = [], []
    for e, (p, g) in enumerate(edges):
        rows.extend((p, len(aggregated)+g))
        columns.extend((e, e))
    matrix = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(aggregated)+len(keys), len(edges))).tocsr()
    feasible = linprog(np.zeros(len(edges)), A_eq=matrix,
        b_eq=[*aggregated.values(), *targets.values()], bounds=(0, None), method="highs")
    if not feasible.success:
        return dict(report, status="infeasible", error="Requested caption proportions are impossible with the available modes and item exposure")
    active = np.flatnonzero(np.array(list(targets.values())) > 0)
    target = np.array(list(targets.values()))[active]
    positive = group_base[:, active]
    logs = np.full_like(positive, -np.inf)
    np.log(positive, out=logs, where=positive > 0)

    def evaluate(parameters):
        factors = np.r_[0., parameters]
        logp = logs+factors
        return (np.exp(logp-logsumexp(logp, axis=1)[:, None])*counts[:, None]).sum(axis=0)

    parameters = np.zeros(len(active)-1)
    if len(active) > 1:
        result = least_squares(lambda x: evaluate(x)-target, parameters, bounds=(-40, 40),
                               ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000)
        parameters = result.x
    predicted = evaluate(parameters)
    error = float(np.max(abs(predicted-target)))
    multipliers = np.zeros(len(keys))
    multipliers[active] = np.exp(np.r_[0., parameters])
    weights = np.asarray(prior)*multipliers[group_index]
    weights /= weights.sum()
    achieved = {key: float(predicted[list(active).index(i)]) if i in active else 0. for i, key in enumerate(keys)}
    recipe = ",\n".join(f"{mode}={weight:.17g}" for mode, weight in zip(modes, weights) if weight > 0)
    return dict(report, status="ready" if error <= tolerance else "outside_tolerance", achieved=achieved,
        maximum_error=error, weights=dict(zip(modes, weights.tolist())), recipe=recipe,
        error=None if error <= tolerance else "Could not fit caption targets within tolerance; inspect availability and report")


def availability(caption, item, runtime, modes, options):
    if not runtime.is_merged_caption_text(caption):
        raise ValueError("Caption target calibration requires merged captions for every retained item")
    sections = runtime.parse_merged_caption_sections(caption)
    if caption.lstrip("\ufeff\r\n \t").startswith(runtime.NLP_MERGED_CAPTION_BEGIN):
        sections = policy.prepare(sections, options, vars(runtime), runtime.get_nlp_caption_filter_pattern(item))
    else:
        sections = policy.with_extra_tags(dict(sections, tags_sparse=sections.get("tags", "")), options)
    pattern = tuple(all(runtime.merged_caption_mode_is_available(sections, part.strip(), options)
                        for part in mode.split("+")) for mode in modes)
    if not any(pattern):
        raise ValueError("An item has no available configured caption candidate; add a fallback to merged_caption_mode_weights")
    return pattern


def save_text(path, text):
    if path.is_file():
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(text)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def calibrate_subset(item, infos, base, runtime, checkpoint_every=128):
    if not item.use_merged_captions:
        raise ValueError("merged_caption_target_proportions requires use_merged_captions=true")
    tolerance = item.merged_caption_target_tolerance
    if type(tolerance) not in (float, int) or not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("merged_caption_target_tolerance must be a finite fraction between 0 and 1")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    pairs = [("+".join(part.strip() for part in mode.split("+")), weight)
             for mode, weight in runtime.parse_merged_caption_mode_weights(item.merged_caption_mode_weights)]
    modes, prior = map(list, zip(*pairs))
    if len(set(modes)) != len(modes) or any(not math.isfinite(v) or v <= 0 for v in prior):
        raise ValueError("Caption target candidate modes must be unique with positive finite weights")
    if any(len(mode.split("+")) != len(set(mode.split("+"))) or "" in mode.split("+")
           or {"tags", "tags_sparse"} <= set(mode.split("+")) for mode in modes):
        raise ValueError("Caption target composites cannot repeat components or combine tags and tags_sparse")
    targets, groups = parse_targets(item.merged_caption_target_proportions, modes)
    # Selected-mode availability does not require any stochastic caption rendering.
    values = {key: value for key, value in vars(item).items() if not key.startswith("_")}
    analysis_item = SimpleNamespace(**values)
    options = policy.options_for(analysis_item)
    settings = {key: options[key] for key in ("merged_caption_field_preset", "merged_caption_field_exclude",
        "merged_caption_field_weights", "merged_caption_brief_max_words", "merged_caption_brief_max_sentences",
        "merged_caption_sparse_tag_min", "merged_caption_sparse_tag_max", "merged_caption_sparse_protected_tags",
        "enable_nlp_caption_filter", "nlp_caption_filter_terms", "merged_caption_extra_tags")}
    engine = digest([hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ("train_util.py", "caption_processing.py", "merged_caption_options.py", "caption_targets.py")])
    def source_identity(value):
        if not value:
            return ""
        return str(value) if "://" in str(value) else str(Path(value).expanduser().resolve())
    identity = dict(version=VERSION, engine=engine, modes=modes, settings=settings,
        image_dir=source_identity(getattr(item, "image_dir", "")), metadata_file=source_identity(getattr(item, "metadata_file", "")))
    directory = Path(item.merged_caption_target_cache_dir).expanduser() if item.merged_caption_target_cache_dir else Path(base)/".cache"/"caption_targets"
    if not directory.is_absolute():
        directory = Path(base)/directory
    directory.mkdir(parents=True, exist_ok=True)
    path = directory.resolve()/(digest(identity)+".sqlite")
    patterns = Counter()
    stats = dict(path=str(path), built=0, reused=0, images=0, exposures=0)
    logger.info("Preparing selected-caption targets for %s: %s", item.image_dir, path)
    with cache_lock(path):
        conn = sqlite3.connect(path, timeout=60)
        try:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not tables:
                conn.execute("BEGIN")
                conn.execute("CREATE TABLE availability (key TEXT PRIMARY KEY, pattern TEXT NOT NULL)")
                conn.execute("CREATE TABLE fits (key TEXT PRIMARY KEY, report TEXT NOT NULL)")
                conn.commit()
            elif tables != {"availability", "fits"}:
                raise ValueError(f"Invalid caption target cache schema: {path}")
            pending = 0
            try:
                for info in infos:
                    exposure = int(info.num_repeats)
                    if exposure <= 0:
                        continue
                    key = digest(info.caption)
                    row = conn.execute("SELECT pattern FROM availability WHERE key=?", (key,)).fetchone()
                    if row:
                        pattern = tuple(json.loads(row[0]))
                        if len(pattern) != len(modes) or not any(pattern) or any(type(value) is not bool for value in pattern):
                            raise ValueError(f"Invalid availability record in caption target cache: {path}")
                        stats["reused"] += 1
                    else:
                        pattern = availability(info.caption, analysis_item, runtime, modes, options)
                        conn.execute("INSERT INTO availability VALUES (?, ?)", (key, json.dumps(pattern)))
                        stats["built"] += 1
                        pending += 1
                        if pending >= checkpoint_every:
                            conn.commit()
                            pending = 0
                    patterns[pattern] += exposure
                    stats["images"] += 1
                    stats["exposures"] += exposure
                    if stats["images"] % 5000 == 0:
                        logger.info("Caption target availability: %s", stats)
            except BaseException:
                conn.commit()
                raise
            if pending:
                conn.commit()
            if not patterns:
                raise ValueError("No retained items for caption target calibration")
            pattern_counts = [[list(pattern), count] for pattern, count in sorted(patterns.items())]
            fit_key = digest([pattern_counts, prior, targets, groups, tolerance])
            row = conn.execute("SELECT report FROM fits WHERE key=?", (fit_key,)).fetchone()
            if row:
                report = json.loads(row[0])
                stats["fit_reused"] = True
            else:
                report = fit(patterns, modes, prior, targets, groups, tolerance)
                report.update(version=VERSION, identity=identity, original_weights=dict(pairs),
                    pattern_counts=pattern_counts, exposures=stats["exposures"],
                    notes="Selected modes before dropout. Exposure-weighted within this subset; finite draws and bucket padding can differ.")
                conn.execute("INSERT INTO fits VALUES (?, ?)", (fit_key, json.dumps(report)))
                conn.commit()
                stats["fit_reused"] = False
            report_path = path.with_suffix("."+fit_key[:16]+".report.json")
            save_text(report_path, json.dumps(report, indent=2, allow_nan=False))
            stats["report_path"] = str(report_path)
            if report["status"] != "ready":
                raise ValueError(f"{report['error']}. Bounds: floors={report['floors']}, ceilings={report['ceilings']}. Report: {report_path}")
            weights_path = report_path.with_suffix(".weights.toml")
            save_text(weights_path, '# Fitted selected-mode weights; do not apply post-dropout proportions to this target.\n'
                      'merged_caption_mode_weights = """\n'+report["recipe"]+'\n"""\n')
            stats["weights_path"] = str(weights_path)
        finally:
            conn.close()
    logger.info("Selected-caption targets ready: %s; achieved=%s", stats, report["achieved"])
    return report, stats


def prepare_dataset_targets(dataset, base, runtime):
    owner = getattr(dataset, "dreambooth_dataset_delegate", dataset)
    by_subset = {}
    for key, info in owner.image_data.items():
        subset = owner.image_to_subset[key]
        if getattr(subset, "merged_caption_target_proportions", "") and subset.num_repeats > 0:
            by_subset.setdefault(id(subset), (subset, []))[1].append(info)
    results = []
    for subset, infos in by_subset.values():
        report, stats = calibrate_subset(subset, infos, base, runtime)
        subset.merged_caption_mode_weights = report["recipe"]
        # ControlNet's actual caption processing uses its DreamBooth delegate.
        # Keep the outer configuration display in agreement with that delegate.
        if owner is not dataset:
            for outer in dataset.subsets:
                if outer.image_dir == subset.image_dir and outer.merged_caption_target_proportions == subset.merged_caption_target_proportions:
                    outer.merged_caption_mode_weights = report["recipe"]
        results.append(stats)
    dataset._caption_target_results = results
    return results
