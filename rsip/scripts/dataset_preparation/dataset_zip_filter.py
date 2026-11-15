"""Resolve study geography from heterogeneous metadata and apply train/test splits."""

import csv
import os
import stat
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from rsip.scripts.dataset_preparation.common import (
    _column,
    _read_csv,
    _state,
    _text,
    _zip3,
    collate_metadata,
)
from rsip.scripts.dataset_preparation.filter_reports import write_zip_filter_report


DEFAULT_TEST_SET_ZIPS_PATH = Path(
    "/NAS/Medical/Lungs/Medtronic/lung_seg/test_set_limitations/test_set_zips.csv"
)
DEFAULT_TRAIN_SET_ZIPS_PATH = DEFAULT_TEST_SET_ZIPS_PATH.with_name("train_set_zips.csv")

RULE_FIELDS = {"site": "sites", "zipcode": "zipcodes", "state": "states"}


def collate_zip_metadata(metadata_folder: str | Path) -> tuple[dict, dict]:
    """Compatibility wrapper for shared metadata collation and persistence."""
    return collate_metadata(metadata_folder)


def _rule_value(field: str, value: str) -> str:
    if field == "site":
        return _text(value).casefold()
    if field == "state":
        return _state(value)
    if field == "zipcode":
        normalized = _zip3(value)
        if normalized is None:
            raise ValueError(f"Invalid rule ZIP: {value!r}")
        return normalized
    raise ValueError(f"Unknown rule field: {field!r}")


def _write_rules(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Replace a rule CSV atomically, preserving its permissions and columns."""
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.chmod(mode)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class _RuleTable:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        frame, _ = _read_csv(self.path)
        frame.columns = [_column(column) for column in frame.columns]
        if not {"site", "zipcode"}.issubset(frame.columns):
            raise ValueError(f"Rule file {path} must contain site and zipcode columns")
        # Accept older two-column CSVs; saved additions upgrade their schema.
        if "state" not in frame:
            frame["state"] = ""
        self.columns = list(frame.columns)
        self.rows = frame.to_dict("records")
        self.indexes = {field: defaultdict(list) for field in RULE_FIELDS}
        for row_number, row in enumerate(self.rows, 2):
            for field in RULE_FIELDS:
                if not _text(row[field]):
                    continue
                try:
                    value = _rule_value(field, row[field])
                except ValueError as exc:
                    raise ValueError(f"{path}, row {row_number}: {exc}") from exc
                self.indexes[field][value].append({
                    "file": str(self.path), "row": row_number,
                    "field": field, "value": value,
                })

    def matches(self, field: str, values: list[str]) -> list[dict]:
        return [match for value in values for match in self.indexes[field].get(value, [])]


class DatasetZipFilter:
    """Per-run metadata and opposite-split restrictions, matched site → ZIP → state."""

    def __init__(
        self, metadata_folder: str | Path,
        test_set_zips_path: str | Path = DEFAULT_TEST_SET_ZIPS_PATH,
        train_set_zips_path: str | Path = DEFAULT_TRAIN_SET_ZIPS_PATH,
    ):
        self.test_set_zips_path = Path(test_set_zips_path)
        self.train_set_zips_path = Path(train_set_zips_path)
        if self.test_set_zips_path.resolve() == self.train_set_zips_path.resolve():
            raise ValueError("Train and test rule files must be different files")
        self._reload_rules()
        self.metadata, self.diagnostics = collate_metadata(metadata_folder)

    def _reload_rules(self) -> None:
        self.tables = {
            "test": _RuleTable(self.test_set_zips_path),
            "train": _RuleTable(self.train_set_zips_path),
        }

    def classify(self, entry: dict | None) -> dict:
        """Assign train/test geography, independently of the requested run split.

        Check for a linked case entry, at least one usable ZIP, and conflicting
        identity evidence first. Then visit site, ZIP, state in that order:
        reject ambiguous values at the current level before matching both rule
        tables. A match in one table assigns that split; matches in both return
        conflicting_rules. Either result stops evaluation, so lower-priority
        metadata conflicts/rules cannot overturn a site or ZIP match.

        Return assigned_split=None with a reason when unresolved, including
        new_rule_required when no level matches. apply() compares the assigned
        split with the requested split and records the actual filtering decision.
        """
        result = {
            "assigned_split": None, "reason": None,
            "matched_level": None, "matching_rules": {},
        }
        if entry is None:
            return {**result, "reason": "missing_metadata"}
        # A site or state rule cannot rescue a case without usable ZIP data.
        if not entry["zipcodes"]:
            reason = "invalid_zipcode" if entry["invalid_zipcodes"] else "missing_zipcode"
            return {**result, "reason": reason}
        if entry["identity_conflicts"]:
            return {**result, "reason": "conflicting_identity"}
        for field, metadata_field in RULE_FIELDS.items():
            values = entry[metadata_field]
            if len(values) > 1 or (field == "zipcode" and entry["invalid_zipcodes"]):
                return {**result, "reason": f"conflicting_{field}_metadata"}
            matches = {
                split: table.matches(field, values) for split, table in self.tables.items()
            }
            matches = {split: rows for split, rows in matches.items() if rows}
            if matches:
                result.update(matched_level=field, matching_rules=matches)
                if len(matches) > 1:
                    return {**result, "reason": "conflicting_rules"}
                return {
                    **result, "assigned_split": next(iter(matches)),
                    "reason": f"matched_{field}",
                }
        return {**result, "reason": "new_rule_required"}

    def add_rule(self, dataset_split: str, field: str, value: str) -> bool:
        """Persist one rule and reload both CSVs; return False for an existing rule."""
        if dataset_split not in {"train", "test"}:
            raise ValueError("dataset_split must be 'train' or 'test'")
        value = _rule_value(field, value)
        if not value:
            raise ValueError("A new rule must have a nonempty value")
        self._reload_rules()
        table = self.tables[dataset_split]
        if value in table.indexes[field]:
            return False
        other_split = "test" if dataset_split == "train" else "train"
        if value in self.tables[other_split].indexes[field]:
            raise ValueError(f"{field} {value!r} already has a rule in the {other_split} CSV")
        row = dict.fromkeys(table.columns, "")
        row[field] = value
        _write_rules(table.path, table.rows + [row], table.columns)
        self._reload_rules()
        return True

    def add_entry(
        self, dataset_split: str, *, site: str = "", zipcode: str = "", state: str = "",
    ) -> bool:
        """Save all available geography in one row, without duplicating an entry."""
        if dataset_split not in {"train", "test"}:
            raise ValueError("dataset_split must be 'train' or 'test'")
        values = {
            field: _rule_value(field, value) if _text(value) else ""
            for field, value in {"site": site, "zipcode": zipcode, "state": state}.items()
        }
        if not any(values.values()):
            raise ValueError("A new entry must have at least one nonempty value")
        self._reload_rules()
        table = self.tables[dataset_split]
        for existing in table.rows:
            normalized = {
                field: _rule_value(field, existing[field]) if _text(existing[field]) else ""
                for field in RULE_FIELDS
            }
            if normalized == values:
                return False
        other_split = "test" if dataset_split == "train" else "train"
        for field, value in values.items():
            if value and value in self.tables[other_split].indexes[field]:
                raise ValueError(f"{field} {value!r} already has a rule in the {other_split} CSV")
        row = dict.fromkeys(table.columns, "")
        row.update(values)
        _write_rules(table.path, table.rows + [row], table.columns)
        self._reload_rules()
        return True

    def _pending_assignments(self, mapping: dict[str, list]) -> list[dict]:
        groups = {}
        for case_id, series in mapping.items():
            if not series:
                continue
            entry = self.metadata.get(_text(case_id))
            if self.classify(entry)["reason"] != "new_rule_required":
                continue
            key = tuple(tuple(entry[field]) for field in RULE_FIELDS.values())
            group = groups.setdefault(key, {
                "sites": entry["sites"], "zipcodes": entry["zipcodes"],
                "states": entry["states"], "case_ids": [],
            })
            group["case_ids"].append(case_id)
        return list(groups.values())

    def _prompt_for_new_rules(self, mapping: dict[str, list], dataset_split: str) -> None:
        groups = self._pending_assignments(mapping)
        if not groups:
            return
        destination = self.tables[dataset_split].path
        print(
            f"{len(groups)} new geography entry/entries must be added to {destination} "
            f"for split '{dataset_split}' before these cases can be included. "
            "Each row will contain all available site, ZIP, and state information."
        )
        entries = []
        for group in groups:
            entry = {
                field: group[metadata_field][0] if group[metadata_field] else ""
                for field, metadata_field in RULE_FIELDS.items()
            }
            entries.append(entry)
            print(
                f"  site={entry['site'] or '(missing)'}, zipcode={entry['zipcode']}, "
                f"state={entry['state'] or '(missing)'} ({len(group['case_ids'])} case(s))"
            )
        while True:
            try:
                answer = input(f"Add all entries above to {destination}? [Y/n]: ").strip().casefold()
            except (EOFError, OSError):
                print("No interactive input available; unmatched cases remain excluded.")
                return
            if answer in {"n", "no"}:
                return
            if answer in {"", "y", "yes"}:
                break
            print("Enter y to save all available information, or n to leave cases excluded.")
        # Save every initial group, even if the first row's state/site rule also
        # classifies later groups. Their distinct ZIP/site information must survive.
        for entry in entries:
            try:
                added = self.add_entry(dataset_split, **entry)
            except ValueError as exc:
                print(f"Entry was not saved: {exc}")
                continue
            print(f"{'Saved' if added else 'Already present'} {entry} in {destination}.")

    def apply(
        self, mapping: dict[str, list], dataset_split: str,
        output_json_path: str | Path | None = None,
        *, prompt_for_new_rules: bool = False,
    ) -> dict[str, list]:
        """Copy a selected-series mapping, emptying excluded or unresolved studies."""
        if dataset_split not in {"train", "test"}:
            raise ValueError("dataset_split must be 'train' or 'test'")
        if prompt_for_new_rules and sys.stdin.isatty():
            self._prompt_for_new_rules(mapping, dataset_split)
        filtered, studies = {}, {}
        for case_id, series in mapping.items():
            entry = self.metadata.get(_text(case_id))
            classification = self.classify(entry) if series else {
                "assigned_split": None, "reason": "no_selected_series",
                "matched_level": None, "matching_rules": {},
            }
            assigned_split = classification["assigned_split"]
            filtered[case_id] = list(series) if assigned_split == dataset_split else []
            decision = (
                "skipped" if not series else "unresolved" if assigned_split is None
                else "kept" if filtered[case_id] else "excluded"
            )
            studies[case_id] = {
                **classification, "decision": decision,
                "exclusion_reason": (
                    None if not series else classification["reason"] if assigned_split is None
                    else "forbidden_by_opposite_list" if assigned_split != dataset_split
                    else None
                ),
                "input_series_count": len(series),
                "output_series_count": len(filtered[case_id]), "metadata": entry,
            }
        counts = Counter(study["decision"] for study in studies.values())
        summary = {key: counts[key] for key in ("kept", "excluded", "unresolved", "skipped")}
        summary.update(
            input_cases=len(mapping), evaluated_cases=len(mapping) - counts["skipped"],
            removed_cases=counts["excluded"] + counts["unresolved"],
        )
        print(
            f"ZIP filter ({dataset_split}): {summary['evaluated_cases']} evaluated, "
            f"{summary['kept']} kept, {summary['removed_cases']} excluded by ZIP filter "
            f"({summary['excluded']} forbidden, {summary['unresolved']} unresolved); "
            f"{summary['skipped']} already excluded before ZIP filter."
        )
        exclusion_counts = Counter()
        for study in studies.values():
            if study["decision"] == "excluded":
                exclusion_counts[f"opposite_list_{study['matched_level']}"] += 1
            elif study["decision"] == "unresolved":
                exclusion_counts[study["reason"]] += 1
        if exclusion_counts:
            opposite = "train" if dataset_split == "test" else "test"
            labels = {
                "opposite_list_site": f"{opposite} site rule",
                "opposite_list_zipcode": f"{opposite} ZIP rule",
                "opposite_list_state": f"{opposite} state rule",
                "missing_metadata": "missing study metadata mapping",
                "missing_zipcode": "missing ZIP", "invalid_zipcode": "invalid ZIP",
                "conflicting_identity": "conflicting study identifiers",
                "conflicting_site_metadata": "conflicting site metadata",
                "conflicting_zipcode_metadata": "conflicting/invalid ZIP metadata",
                "conflicting_state_metadata": "conflicting state metadata",
                "conflicting_rules": "conflicting train/test rules",
                "new_rule_required": "new CSV entry required",
            }
            reasons = "; ".join(
                f"{labels.get(reason, reason)}: {count}"
                for reason, count in sorted(exclusion_counts.items())
            )
            print(f"ZIP filter exclusion reasons: {reasons}.")
        pending = self._pending_assignments(mapping)
        if pending:
            print(
                f"{len(pending)} new geography group(s) remain excluded. "
                f"Add their available geography to {self.tables[dataset_split].path}; "
                "enable prompt_for_new_rules in an interactive terminal to save additions."
            )
        rule_conflicts = {
            case_id: study["matching_rules"] for case_id, study in studies.items()
            if study["reason"] == "conflicting_rules"
        }
        if rule_conflicts:
            print(f"Conflicting train/test rules: {len(rule_conflicts)} case(s) excluded from both splits.")
        print(
            f"Metadata collation (all source files): {len(self.metadata)} studies; "
            f"{len(self.diagnostics['unresolved_rows'])} source rows without a resolved study ID."
        )
        if output_json_path is not None:
            output_path = Path(output_json_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path = output_path.with_name(f"{output_path.stem}_zip_metadata.csv")
            with metadata_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "case_id", "site", "zipcode", "state", "source_files",
                ])
                writer.writeheader()
                for case_id, entry in self.metadata.items():
                    writer.writerow({
                        "case_id": case_id, "site": ";".join(entry["sites"]),
                        "zipcode": ";".join(entry["zipcodes"]),
                        "state": ";".join(entry["states"]),
                        "source_files": ";".join(sorted({
                            source["file"] for source in
                            entry["sources"] + entry["identity_conflicts"]
                        })),
                    })
            write_zip_filter_report({
                "dataset_split": dataset_split,
                "test_set_zips_path": str(self.test_set_zips_path),
                "train_set_zips_path": str(self.train_set_zips_path),
                "summary": summary, "studies": studies,
                "exclusion_counts_by_reason": dict(exclusion_counts),
                "pending_assignments": pending, "conflicting_rules": rule_conflicts,
                "metadata_resolution": self.diagnostics,
            }, output_path.with_name(f"{output_path.stem}_zip_filter_report.csv"))
        return filtered
