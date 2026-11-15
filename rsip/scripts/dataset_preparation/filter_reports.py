"""Readable filter audits and conversion of historical JSON reports.

The pipeline selects series, deduplicates patients, filters by minimum tier,
then filters by train/test geography. Each report describes its own stage:
a tier-stage kept case can still be excluded by the later ZIP stage.

These helpers format recorded decisions; they do not classify cases, read
metadata/DICOMs, or edit split rules. Reason codes come from
DatasetZipFilter.classify/apply and filter_mapping_by_minimal_tier. See
README.txt in this folder for rule precedence and the report reason glossary.

Convert an existing directory without loading metadata or DICOMs with:
    python -m rsip.scripts.dataset_preparation.filter_reports debug

Conversion preserves the JSON snapshot's decisions and overwrites matching
CSVs. It cannot incorporate metadata or rules added after that snapshot.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ZIP_COLUMNS = (
    "case_id", "decision", "explanation", "reason_code", "exclusion_reason",
    "requested_split", "assigned_split", "input_series_count", "output_series_count",
    "site", "zipcode", "state", "invalid_zipcodes", "matched_level",
    "conflict_details", "train_rules", "test_rules", "source_locations",
    "train_set_zips_path", "test_set_zips_path",
)
TIER_COLUMNS = (
    "case_id", "case_decision", "case_explanation", "case_reason_code",
    "input_series_count", "output_series_count", "minimal_tier",
    "series_id", "series_path", "tier_rank", "series_decision",
    "series_explanation", "series_reason_code",
    "low_reasons", "medium_reasons", "unverified_reasons",
)
ISSUE_COLUMNS = (
    "reason_code", "explanation", "candidate_case_ids",
    "study_ids", "row_ids", "accession_numbers",
    "site", "zipcode", "state", "invalid_zipcodes",
    "source_file", "source_sheet", "source_row",
)


def _join(values) -> str:
    return "; ".join(str(value) for value in (values or []) if value is not None)


def _source(source: dict) -> str:
    details = []
    if source.get("sheet") is not None:
        details.append(f"sheet {source['sheet']}")
    if source.get("row") is not None:
        details.append(f"row {source['row']}")
    if source.get("matched_by"):
        details.append(f"matched by {source['matched_by']}")
    if source.get("states"):
        details.append(f"states {_join(source['states'])}")
    location = source.get("file") or ""
    return f"{location} ({', '.join(details)})" if details else location


def _rules(rules: list[dict]) -> str:
    return _join([
        f"{rule.get('field', '')}={rule.get('value', '')} at {_source(rule)}"
        for rule in rules
    ])


def _conflicts(metadata: dict) -> str:
    """Describe all recorded metadata issues for one case's conflict_details cell.

    metadata is a collated case entry, or {} when unavailable. Its sites,
    zipcodes, and states are already normalized, distinct candidate lists;
    repeated agreeing source rows therefore do not count as conflicting values.
    Multiple candidates, any invalid ZIP candidates, and source locations for
    conflicting study identifiers are joined into readable text. Missing fields
    are allowed for historical reports; no recorded issues produces "".

    This is an evidence summary, not the classification verdict. classify()
    checks conflicts only as it reaches each rule level. For example, a usable
    ZIP and an unambiguous matching site can keep a case despite conflicting
    state candidates. Inspect reason_code/explanation for the deciding issue.
    Train/test rule conflicts are added separately by write_zip_filter_report;
    they concern the rule tables rather than the case's source metadata.
    """
    details = []
    for field, label in (("sites", "Sites"), ("zipcodes", "ZIPs"), ("states", "States")):
        values = metadata.get(field) or []
        if len(values) > 1:
            details.append(f"{label}: {_join(values)}")
    if metadata.get("invalid_zipcodes"):
        details.append(f"Invalid ZIPs: {_join(metadata['invalid_zipcodes'])}")
    if metadata.get("identity_conflicts"):
        details.append("Conflicting study identifiers at " + _join([
            _source(source) for source in metadata["identity_conflicts"]
        ]))
    return _join(details)


def _zip_explanation(study: dict, report: dict, conflicts: str, rule_text: str) -> str:
    """Explain one recorded ZIP-stage outcome without repeating rule evaluation.

    study contains the classifier's reason, assigned_split, matched_level, and
    the kept/excluded/unresolved/skipped decision added by apply(). report holds
    the requested dataset_split and rule-file paths. conflicts is formatted
    metadata/rule evidence; rule_text includes split names, matched field/value,
    and file/row references. These inputs are prepared by write_zip_filter_report.

    A matched_* reason identifies the winning rule level, regardless of whether
    its assigned split is the requested split. apply() keeps a requested-split
    match and excludes an opposite-split match (whose exclusion_reason is
    forbidden_by_opposite_list). conflicting_rules means both lists matched at
    the first matching level, leaving the case unresolved for either split.

    missing_metadata means no case entry was linked from that run's inputs;
    missing_zipcode/invalid_zipcode mean an entry exists without a usable ZIP.
    new_rule_required means usable geography has no matching rule. Cases with
    no incoming selected series are skipped before classification. See the
    README glossary for metadata conflicts and the exact decision order.

    Missing reasons produce blank text; unknown historical reason codes are
    displayed as words so conversion can retain them without inventing a rule.
    """
    reason = study.get("reason")
    if not reason:
        return ""
    requested = report.get("dataset_split") or "requested"
    assigned = study.get("assigned_split") or ""
    if reason == "no_selected_series":
        return "Skipped: no selected series reached the ZIP filter."
    if reason.startswith("matched_"):
        outcome = (
            f"Kept for {requested}." if study.get("decision") == "kept"
            else f"Excluded from {requested}: assigned to {assigned}."
        )
        return f"{outcome} Matched {study.get('matched_level') or reason[8:]} rule: {rule_text}"
    if reason == "conflicting_rules":
        return f"Excluded from both splits: train and test rules match at the same level. {rule_text}"
    if reason.startswith("conflicting_"):
        label = {
            "conflicting_identity": "study identifiers",
            "conflicting_site_metadata": "site metadata",
            "conflicting_zipcode_metadata": "ZIP metadata",
            "conflicting_state_metadata": "state metadata",
        }.get(reason, reason.replace("_", " "))
        return f"Unresolved: conflicting {label}. {conflicts}".rstrip()
    explanations = {
        "missing_metadata": "Unresolved: no metadata mapping was found for this case.",
        "missing_zipcode": "Unresolved: no ZIP is available; a usable ZIP is required.",
        "invalid_zipcode": f"Unresolved: no usable ZIP. {conflicts}".rstrip(),
        "new_rule_required": (
            f"Unresolved: no site, ZIP, or state rule matches. Add this geography to "
            f"{report.get(f'{requested}_set_zips_path') or 'the requested split rule CSV'}."
        ),
    }
    return explanations.get(reason, reason.replace("_", " ").capitalize())


def _write_csv(path: str | Path, columns: tuple[str, ...], rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_zip_filter_report(report: dict, output_path: str | Path) -> None:
    """Write one row per case and a companion CSV of unresolved source rows."""
    rows = []
    for case_id, study in sorted((report.get("studies") or {}).items()):
        metadata = study.get("metadata") or {}
        matching = study.get("matching_rules") or {}
        train_rules = _rules(matching.get("train") or [])
        test_rules = _rules(matching.get("test") or [])
        rule_text = _join([
            f"{split}: {text}" for split, text in (("train", train_rules), ("test", test_rules))
            if text
        ])
        conflicts = _conflicts(metadata)
        if study.get("reason") == "conflicting_rules":
            conflicts = _join([text for text in (conflicts, f"Conflicting rules: {rule_text}") if text])
        rows.append({
            "case_id": case_id, "decision": study.get("decision"),
            "explanation": _zip_explanation(study, report, conflicts, rule_text),
            "reason_code": study.get("reason"), "exclusion_reason": study.get("exclusion_reason"),
            "requested_split": report.get("dataset_split"),
            "assigned_split": study.get("assigned_split"),
            "input_series_count": study.get("input_series_count"),
            "output_series_count": study.get("output_series_count"),
            "site": _join(metadata.get("sites")), "zipcode": _join(metadata.get("zipcodes")),
            "state": _join(metadata.get("states")),
            "invalid_zipcodes": _join(metadata.get("invalid_zipcodes")),
            "matched_level": study.get("matched_level"), "conflict_details": conflicts,
            "train_rules": train_rules, "test_rules": test_rules,
            "source_locations": _join([
                _source(source) for source in metadata.get("sources") or []
            ]),
            "train_set_zips_path": report.get("train_set_zips_path"),
            "test_set_zips_path": report.get("test_set_zips_path"),
        })
    _write_csv(output_path, ZIP_COLUMNS, rows)

    issues = []
    for issue in (report.get("metadata_resolution") or {}).get("unresolved_rows") or []:
        identifiers = issue.get("identifiers") or {}
        reason = issue.get("reason")
        explanation = {
            "missing_identity_mapping": "No study could be linked to these source identifiers.",
            "conflicting_identity": "Source identifiers point to multiple conflicting studies.",
        }.get(reason, (reason or "").replace("_", " ").capitalize())
        issues.append({
            "reason_code": reason, "explanation": explanation,
            "candidate_case_ids": _join(issue.get("candidate_case_ids")),
            "study_ids": _join(identifiers.get("study_ids")),
            "row_ids": _join(identifiers.get("row_id")),
            "accession_numbers": _join(identifiers.get("accession_number")),
            "site": _join(issue.get("sites")), "zipcode": _join(issue.get("zipcodes")),
            "state": _join(issue.get("states")),
            "invalid_zipcodes": _join(issue.get("invalid_zipcodes")),
            "source_file": issue.get("file"), "source_sheet": issue.get("sheet"),
            "source_row": issue.get("row"),
        })
    path = Path(output_path)
    issues_path = path.with_name(f"{path.stem.removesuffix('_zip_filter_report')}_zip_metadata_issues.csv")
    _write_csv(issues_path, ISSUE_COLUMNS, issues)


def _tier_explanation(reason: str | None, minimum: str, tier: str = "") -> str:
    """Explain a tier-stage reason at series level, or case level if tier is blank.

    A case passes when any incoming selected series meets the threshold; each
    series still has its own outcome. low/medium/unverified reason columns
    explain the evaluated tier and remain separate from the threshold decision.
    """
    if reason == "no_selected_series":
        return "No selected series reached the tier filter."
    if reason == "meets_minimal_tier":
        return (
            f"Tier {tier} meets the minimum tier {minimum}." if tier
            else f"At least one selected series meets the minimum tier {minimum}."
        )
    if reason == "below_minimal_tier":
        return (
            f"Tier {tier} is below the minimum tier {minimum}." if tier
            else f"All selected series are below the minimum tier {minimum}."
        )
    return (reason or "").replace("_", " ").capitalize()


def write_tier_filter_report(report: dict, output_path: str | Path) -> None:
    """Write series decisions with repeated case context, including empty cases."""
    minimum = report.get("minimal_tier") or ""
    rows = []
    for case_id, study in sorted((report.get("studies") or {}).items()):
        for series in sorted(study.get("series") or [{}], key=lambda item: item.get("series_path") or ""):
            series_path = series.get("series_path") or ""
            path = Path(series_path)
            series_id = (path.parent.name if path.name.lower() == "instances" else path.name) if series_path else ""
            rows.append({
                "case_id": case_id, "case_decision": study.get("decision"),
                "case_explanation": _tier_explanation(study.get("reason"), minimum),
                "case_reason_code": study.get("reason"),
                "input_series_count": study.get("input_series_count"),
                "output_series_count": study.get("output_series_count"), "minimal_tier": minimum,
                "series_id": series_id, "series_path": series_path, "tier_rank": series.get("tier_rank"),
                "series_decision": series.get("decision"),
                "series_explanation": _tier_explanation(series.get("reason"), minimum, series.get("tier_rank") or ""),
                "series_reason_code": series.get("reason"),
                **{key: series.get(key) for key in ("low_reasons", "medium_reasons", "unverified_reasons")},
            })
    _write_csv(output_path, TIER_COLUMNS, rows)


def convert_reports(directory: str | Path) -> list[Path]:
    """Convert only ZIP/tier JSON sidecars in a directory, preserving originals.

    Matching CSVs are overwritten with the JSON's historical decisions. This
    does not reevaluate cases against current metadata or split rules; avoid
    converting an old JSON over a newer pipeline CSV you want to retain.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    converted = []
    for suffix, exporter in (("zip", write_zip_filter_report), ("tier", write_tier_filter_report)):
        for source in sorted(directory.glob(f"*_{suffix}_filter_report.json")):
            with source.open(encoding="utf-8") as handle:
                report = json.load(handle)
            destination = source.with_suffix(".csv")
            exporter(report, destination)
            converted.append(destination)
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing historical filter JSON reports")
    args = parser.parse_args()
    converted = convert_reports(args.directory)
    print(f"Converted {len(converted)} filter reports to CSV in {args.directory}; JSON originals retained.")


if __name__ == "__main__":
    main()
