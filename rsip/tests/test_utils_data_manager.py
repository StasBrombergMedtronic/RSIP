from rsip.src.utils.data_manager.paths import locate_files


def test_locate_files_follows_symlinked_case_directories(tmp_path):
    real_case_dir = tmp_path / "real" / "case_001"
    real_case_dir.mkdir(parents=True)
    ct_path = real_case_dir / "CT.nii.gz"
    ct_path.write_text("ct")

    links_dir = tmp_path / "links"
    links_dir.mkdir()
    (links_dir / "case_001").symlink_to(real_case_dir, target_is_directory=True)

    records = locate_files(str(links_dir / "{case_id}" / "CT.nii.gz"))

    assert records == [({"case_id": "case_001"}, [str(links_dir / "case_001" / "CT.nii.gz")])]
