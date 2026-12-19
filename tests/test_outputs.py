import json
import sys
import types
from pathlib import Path


phase1 = types.ModuleType("warp_thermal_solver.run_phase1_extraction")
phase1.run_extraction = lambda *_args: {}
phase2 = types.ModuleType("warp_thermal_solver.run_phase2_simulation")
phase2.run_simulation = lambda *_args: "results_direct.vtu"
materials = types.ModuleType("warp_thermal_solver.materials")
materials.DEFAULT_AMBIENT_TEMPERATURE = 298.15
sys.modules.setdefault("warp_thermal_solver.run_phase1_extraction", phase1)
sys.modules.setdefault("warp_thermal_solver.run_phase2_simulation", phase2)
sys.modules.setdefault("warp_thermal_solver.materials", materials)

import start_thermal


def test_run_simulation_includes_vtu_output(tmp_path, monkeypatch):
    experiment_dir = tmp_path / "experiment"
    experiment_dir.mkdir()
    (experiment_dir / "board.kicad_pcb").write_text("board")
    (experiment_dir / "power_map.json").write_text(json.dumps({"U1": 1.0}))

    def fake_extract(_pcb_file, _output_dir):
        return {}

    def fake_simulation(_pcb_file, _power_map_file, output_dir, _ambient_t):
        output_dir.mkdir(parents=True, exist_ok=True)
        vtu = output_dir / "results_direct.vtu"
        vtu.write_text("vtu")
        return str(vtu)

    monkeypatch.setattr(start_thermal, "run_extraction", fake_extract)
    monkeypatch.setattr(start_thermal, "run_simulation", fake_simulation)

    outputs = start_thermal.ThermalOrchestrator().run_simulation(experiment_dir)

    assert str((experiment_dir / "experiment_output" / "results_direct.vtu").resolve()) in outputs
