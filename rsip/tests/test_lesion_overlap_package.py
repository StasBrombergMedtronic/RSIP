from pathlib import Path

import numpy as np

from rsip.scripts.dataset_preparation import generate_lesion_overlap_nrrds as facade
from rsip.scripts.dataset_preparation.lesion_overlap import google_workflow
from rsip.scripts.dataset_preparation.lesion_overlap import pipeline


def _base_header(shape: tuple[int, int, int]) -> dict:
    return {
        "space": "right-anterior-superior",
        "space origin": (0.0, 0.0, 0.0),
        "space directions": [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ],
        "kinds": ["domain", "domain", "domain"],
        "sizes": list(shape),
        "dimension": 3,
        "encoding": "raw",
    }


def _segments(
    labelmap: np.ndarray,
    overlap_counts: list[int],
) -> list[facade.OverlapSegment]:
    return [
        facade.OverlapSegment(
            label_value=index,
            name=f"lesion_{index}",
            overlap_count=overlap_count,
            color=(0.2, 0.7, 0.2),
            extent=facade._extent_from_mask(labelmap == index),
        )
        for index, overlap_count in enumerate(overlap_counts, start=1)
    ]


def test_facade_preserves_recovery_imports_and_removes_only_stale_helpers() -> None:
    expected_names = {
        "OverlapBuildStages",
        "OverlapSegment",
        "_build_connectivity_structure",
        "_build_spatial_step_matrix",
        "_dedupe_segment_names",
        "_extent_from_mask",
        "_find_case_ct_nifti",
        "_pad_segmentation_to_ct_grid",
        "_should_keep_component",
        "_write_overlap_seg_nrrd",
        "append_small_lesion_suffix",
        "build_overlap_segmentation",
        "build_overlap_segmentation_stages",
        "cc_label",
        "filter_overlap_components_for_output",
        "load_seg_nrrd_labelmap",
        "measure_labelmap_mask",
        "nib",
        "nrrd",
        "re",
    }

    assert not (expected_names - set(dir(facade)))
    assert not hasattr(facade, "append_cap_threshold_removed_segments")
    assert not hasattr(facade, "_build_overlap_segmentation_majority_v9")


def test_layered_slicer_nrrd_keeps_names_layers_and_label_values(
    tmp_path: Path,
) -> None:
    data = np.zeros((2, 5, 5, 5), dtype=np.uint16)
    data[0, 1:3, 1:3, 1:3] = 7
    data[1, 3:5, 3:5, 3:5] = 7
    header = _base_header((5, 5, 5))
    header.update(
        {
            "dimension": 4,
            "sizes": list(data.shape),
            "kinds": ["list", "domain", "domain", "domain"],
            "space directions": np.asarray(
                [
                    (np.nan, np.nan, np.nan),
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                ]
            ),
            "Segment0_ID": "first-id-fallback",
            "Segment0_LabelValue": 7,
            "Segment0_Layer": 0,
            "Segment1_Name": "second-name",
            "Segment1_LabelValue": 7,
            "Segment1_Layer": 1,
        }
    )
    path = tmp_path / "layered.seg.nrrd"
    facade.nrrd.write(str(path), data, header)

    labelmap, name_map = facade.load_seg_nrrd_labelmap(path)

    assert labelmap.shape == (5, 5, 5)
    assert np.all(labelmap[1:3, 1:3, 1:3] == 1)
    assert np.all(labelmap[3:5, 3:5, 3:5] == 2)
    assert name_map == {1: "first-id-fallback", 2: "second-name"}


def test_final_cap_prioritizes_full_consensus_then_volume() -> None:
    labelmap = np.zeros((128, 8, 8), dtype=np.uint16)
    lengths = [3, 4, 7, 6, 5, *([3] * 11)]
    for index, length in enumerate(lengths, start=1):
        start = (index - 1) * 8
        labelmap[start : start + length, 1:3, 1:3] = index

    _, capped_segments = facade._cap_filtered_overlap_segments(
        labelmap,
        _segments(labelmap, [2, 2, *([1] * 14)]),
        full_consensus_overlap_count=2,
    )

    retained = [segment.name for segment in capped_segments if segment.overlap_count]
    removed = [
        segment
        for segment in capped_segments
        if segment.name == facade.CAP_THRESHOLD_REMOVED_SEGMENT_NAME
    ]
    assert retained == ["lesion_1", "lesion_2", "lesion_3", "lesion_4", "lesion_5"]
    assert len(removed) == 11


def test_final_cap_counts_only_lesions_that_survive_size_filtering() -> None:
    labelmap = np.zeros((128, 8, 8), dtype=np.uint16)
    for index in range(16):
        start = index * 8
        if index < 2:
            labelmap[start, 1, 1] = index + 1
        else:
            labelmap[start : start + 3, 1:3, 1:3] = index + 1

    filtered_labelmap, filtered_segments = facade.filter_overlap_components_for_output(
        labelmap,
        _base_header(labelmap.shape),
        _segments(labelmap, [1] * 16),
    )
    _, capped_segments = facade._cap_filtered_overlap_segments(
        filtered_labelmap,
        filtered_segments,
        full_consensus_overlap_count=1,
    )

    assert sum(segment.overlap_count > 0 for segment in capped_segments) == 14
    assert (
        sum(
            segment.name == facade.FILTERED_COMPONENT_SEGMENT_NAME
            for segment in capped_segments
        )
        == 2
    )
    assert not any(
        segment.name == facade.CAP_THRESHOLD_REMOVED_SEGMENT_NAME
        for segment in capped_segments
    )


def test_google_csv_and_dry_run_upload_remain_network_free(
    tmp_path: Path,
    capsys,
) -> None:
    csv_text = (
        "ignored preamble\n"
        "Case:,NAS - Nodules 1,NAS - Nodules 2,NAS - Nodules 3\n"
        "case-a,true,yes,1\n"
        "case-b,true,false,1\n"
    )
    assert google_workflow.get_cases_with_nodules_consensus(csv_text) == ["case-a"]

    local_path = tmp_path / "data_nii" / "batch" / "case-a" / "lesions_overlap.seg.nrrd"
    local_path.parent.mkdir(parents=True)
    local_path.write_bytes(b"nrrd")
    result = google_workflow.sync_local_file_to_google_drive(
        object(),
        local_path,
        dry_run=True,
    )

    assert result.action == "dry-run"
    assert result.drive_path == "/data_nii/batch/case-a/lesions_overlap.seg.nrrd"
    assert "[DRY RUN]" in capsys.readouterr().out


def test_review_row_preserves_sheet_layout_and_case_link(
    tmp_path: Path, monkeypatch
) -> None:
    headers = list(facade.GOOGLE_SHEETS_REVIEW_HEADERS.values())
    context = facade.ReviewSheetContext(
        worksheet_title="Review",
        worksheet_id=17,
        header_index={
            google_workflow._normalize_header(header): index
            for index, header in enumerate(headers)
        },
        row_width=len(headers),
        values=[headers],
    )
    case = facade.UploadedOverlapCase(
        case_id="case-a",
        case_dir=tmp_path / "data_nii" / "batch" / "case-a",
        dataset_name="batch",
        medtronic_number="42",
        annotator_name="reader",
    )
    monkeypatch.setattr(
        google_workflow,
        "_get_drive_folder_link_for_case_dir",
        lambda service, case_dir: "https://drive.example/case-a",
    )

    pending = google_workflow.build_review_row(case, context, object())

    assert pending.values == ["case-a", "42", "nodule", "reader", ""]
    assert pending.case_folder_link == "https://drive.example/case-a"


def test_uploaded_review_case_uses_dataset_prefix_and_blank_metadata_fallbacks(
    tmp_path: Path,
    capsys,
) -> None:
    medtronic_case_dir = tmp_path / "Medtronic6-12SEP2025" / "case-a"
    segmed_case_dir = tmp_path / "segmed1_514250-CO2-2996_Lung_CTs" / "case-b"
    blank_case_dir = tmp_path / "_unidentified" / "case-c"

    assert (
        google_workflow.medtronic_number_from_dataset_name(
            medtronic_case_dir.parent.name, medtronic_case_dir
        )
        == "6"
    )
    assert (
        google_workflow.medtronic_number_from_dataset_name(
            segmed_case_dir.parent.name, segmed_case_dir
        )
        == "segmed1"
    )
    assert (
        google_workflow.medtronic_number_from_dataset_name(
            "standalone-dataset", blank_case_dir
        )
        == "standalone-dataset"
    )

    review_case = google_workflow._build_uploaded_overlap_case(
        "case-c", blank_case_dir, {}
    )

    assert review_case.annotator_name == ""
    assert review_case.medtronic_number == ""
    output = capsys.readouterr().out
    assert "blank annotator" in output
    assert "blank Medtronic field" in output


def test_review_row_insertion_reports_each_google_sheets_phase(
    capsys,
) -> None:
    headers = list(facade.GOOGLE_SHEETS_REVIEW_HEADERS.values())
    context = facade.ReviewSheetContext(
        worksheet_title="Review",
        worksheet_id=17,
        header_index={
            google_workflow._normalize_header(header): index
            for index, header in enumerate(headers)
        },
        row_width=len(headers),
        values=[headers],
    )
    pending_row = facade.PendingReviewRow(
        values=["case-a", "42", "nodule", "reader", ""],
        case_folder_link="https://drive.example/case-a",
    )

    class Request:
        def __init__(self, response: dict) -> None:
            self.response = response

        def execute(self) -> dict:
            return self.response

    class ValuesApi:
        def update(self, **kwargs):
            return Request(
                {
                    "updatedRows": 1,
                    "updatedCells": len(headers),
                    "updatedRange": "Review!A2:E2",
                }
            )

        def get(self, **kwargs):
            return Request({"values": [headers, pending_row.values]})

    class SpreadsheetsApi:
        def __init__(self) -> None:
            self.values_api = ValuesApi()

        def batchUpdate(self, **kwargs):
            return Request({})

        def values(self):
            return self.values_api

    class SheetsService:
        def __init__(self) -> None:
            self.api = SpreadsheetsApi()

        def spreadsheets(self):
            return self.api

    google_workflow.insert_review_rows(SheetsService(), context, [pending_row])

    output = capsys.readouterr().out
    assert "Inserting 1 blank review row" in output
    assert "Writing review-row values" in output
    assert "Applying review-row formatting and Drive links" in output
    assert "Starting Google Sheets review-row read-back verification" in output
    assert "Verifying inserted review rows in Google Sheets (attempt 1/3)" in output


def test_drive_folder_cache_is_scoped_and_reuses_shared_prefixes(
    monkeypatch,
) -> None:
    resolutions: list[tuple[str, str]] = []

    def resolve_folder(service, parent_id, folder_name, *, dry_run=False):
        resolutions.append((parent_id, folder_name))
        return f"{parent_id}/{folder_name}"

    monkeypatch.setattr(google_workflow, "get_or_create_folder", resolve_folder)
    cache: dict[tuple[str, str], str] = {}

    first = google_workflow._ensure_folder_path(
        object(),
        "root",
        ["data_nii", "batch", "case-a"],
        dry_run=False,
        folder_cache=cache,
    )
    second = google_workflow._ensure_folder_path(
        object(),
        "root",
        ["data_nii", "batch", "case-b"],
        dry_run=False,
        folder_cache=cache,
    )

    assert first == "root/data_nii/batch/case-a"
    assert second == "root/data_nii/batch/case-b"
    assert [folder_name for _, folder_name in resolutions] == [
        "data_nii",
        "batch",
        "case-a",
        "case-b",
    ]


def test_main_reuses_the_case_selection_csv_snapshot(monkeypatch) -> None:
    csv_text = (
        "ignored preamble\n"
        "Case:,NAS - Nodules 1,NAS - Nodules 2,NAS - Nodules 3\n"
        "case-a,true,true,true\n"
    )
    download_calls: list[str] = []
    runner_calls: list[dict] = []

    def download(url):
        download_calls.append(url)
        return csv_text

    def run(*args, **kwargs):
        runner_calls.append(kwargs)

    monkeypatch.setattr(pipeline, "download_sheet_csv", download)
    monkeypatch.setattr(pipeline, "_build_overlap_for_cases", run)

    pipeline.main()

    assert len(download_calls) == 1
    assert runner_calls[0]["source_csv_text"] == csv_text


def test_internal_batch_runner_downloads_when_no_csv_snapshot_exists(
    monkeypatch,
) -> None:
    csv_text = "ignored preamble\nCase:,nodules annotator 3\n"
    download_calls: list[str] = []

    monkeypatch.setattr(pipeline, "_index_case_dirs", lambda roots: {})
    monkeypatch.setattr(pipeline, "build_google_services", lambda: (object(), None))

    def download(url):
        download_calls.append(url)
        return csv_text

    monkeypatch.setattr(pipeline, "download_sheet_csv", download)

    pipeline._build_overlap_for_cases(
        [],
        [],
        overwrite=False,
        filter_min_major_axis_mm=3.0,
        filter_min_minor_axis_mm=2.0,
        filter_minor_axis_volume_override_mm3=10.0,
        filter_connectivity=26,
        debug_component_measurements=False,
        upload_to_google_drive=True,
        google_drive_dry_run=False,
        source_csv_text=None,
    )

    assert len(download_calls) == 1


def test_uploaded_case_is_queued_even_without_annotator_lookup(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    case_id = "case-a"
    case_dir = tmp_path / "segmed1_dataset" / case_id
    case_dir.mkdir(parents=True)
    for index in range(3):
        (case_dir / f"annotator-{index}.seg.nrrd").touch()

    queued_cases: list[facade.UploadedOverlapCase] = []
    build_uploaded_overlap_case = google_workflow._build_uploaded_overlap_case

    def record_uploaded_case(*args):
        review_case = build_uploaded_overlap_case(*args)
        queued_cases.append(review_case)
        return review_case

    monkeypatch.setattr(
        pipeline, "_index_case_dirs", lambda roots: {case_id: [case_dir]}
    )
    monkeypatch.setattr(pipeline, "build_google_services", lambda: (object(), None))
    monkeypatch.setattr(pipeline, "build_case_annotator_lookup", lambda csv_text: {})
    monkeypatch.setattr(
        pipeline, "build_overlap_segmentation", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        pipeline,
        "_sync_local_file_to_google_drive",
        lambda *args, **kwargs: (None, "case-folder-id"),
    )
    monkeypatch.setattr(pipeline, "_build_uploaded_overlap_case", record_uploaded_case)

    pipeline._build_overlap_for_cases(
        [tmp_path],
        [case_id],
        overwrite=False,
        filter_min_major_axis_mm=3.0,
        filter_min_minor_axis_mm=2.0,
        filter_minor_axis_volume_override_mm3=10.0,
        filter_connectivity=26,
        debug_component_measurements=False,
        upload_to_google_drive=True,
        google_drive_dry_run=False,
        source_csv_text="Case:,Annotator\n",
    )

    assert len(queued_cases) == 1
    assert queued_cases[0].annotator_name == ""
    assert queued_cases[0].medtronic_number == "segmed1"
    assert (
        "Upload complete for case case-a; queueing its review row."
        in capsys.readouterr().out
    )


def test_standalone_filtering_reuses_component_analysis_for_layered_nrrd(
    tmp_path: Path,
) -> None:
    data = np.zeros((2, 8, 8, 8), dtype=np.uint16)
    data[0, 1:4, 1:3, 1:3] = 1
    data[0, 6, 6, 6] = 1
    data[1, 5, 5, 5] = 1
    header = _base_header((8, 8, 8))
    header.update(
        {
            "dimension": 4,
            "sizes": list(data.shape),
            "kinds": ["list", "domain", "domain", "domain"],
            "space directions": np.asarray(
                [
                    (np.nan, np.nan, np.nan),
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                ]
            ),
            "Segment0_Name": "keep-one-component",
            "Segment0_LabelValue": 1,
            "Segment0_Layer": 0,
            "Segment0_Extent": "invalid",
            "Segment1_Name": "remove-entire-segment",
            "Segment1_LabelValue": 1,
            "Segment1_Layer": 1,
            "Segment1_Extent": "5 5 5 5 5 5",
        }
    )
    input_path = tmp_path / "input.seg.nrrd"
    output_path = tmp_path / "filtered.seg.nrrd"
    facade.nrrd.write(str(input_path), data, header)

    stats = facade.filter_seg_nrrd_components(input_path, output_path)
    output_data, output_header = facade.nrrd.read(str(output_path))

    assert stats.segment_count == 2
    assert stats.kept_components == 1
    assert stats.removed_components == 2
    assert output_data.shape == (1, 8, 8, 8)
    assert np.count_nonzero(output_data) == 12
    assert output_header["Segment0_Name"] == "keep-one-component"
    assert output_header["Segment0_Layer"] == "0"
    assert output_header["Segment0_Extent"] == "1 3 1 2 1 2"
    assert "Segment1_Name" not in output_header
