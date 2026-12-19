from pathlib import Path

from input_files import stage_input_file


def test_stage_input_file_copies_existing_local_file(tmp_path):
    source = tmp_path / "source.json"
    destination = tmp_path / "nested" / "power_map.json"
    source.write_text('{"U1": 1.5}')

    def should_not_download(*args):
        raise AssertionError("local files must not be downloaded from storage")

    result = stage_input_file(source, destination, should_not_download)

    assert result == destination
    assert destination.read_text() == '{"U1": 1.5}'


def test_stage_input_file_downloads_storage_object(tmp_path):
    destination = tmp_path / "nested" / "board.kicad_pcb"
    calls = []

    def download(source, target):
        calls.append((source, target))
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text("board")

    result = stage_input_file("users/chip_design/board.kicad_pcb", destination, download)

    assert result == destination
    assert calls == [("users/chip_design/board.kicad_pcb", destination)]
    assert destination.read_text() == "board"
