import os, sys, json
import shutil
import traceback
import zipfile
from omegaconf import OmegaConf
from pathlib import Path

from start_thermal import ThermalOrchestrator
from input_files import stage_input_file
orchestrator = ThermalOrchestrator()
print("************ Copying commons to Feature Folder **************")
dest_commons = "commons"
if os.path.islink(dest_commons):
    os.remove(dest_commons)  # Remove broken symlink
if not os.path.exists(dest_commons):
    shutil.copytree("/home/ubuntu/commons", dest_commons)

from commons.upload_storage_pcb_main import upload_to_storage, download_from_storage
from commons.database_pcb_main import upload_db_main

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


if __name__ == "__main__":
    print("====== THERMAL SIMULATION ==========")
    #CONFIG_FILE = os.environ.get("CONFIG_FILE", "/app/config.yml")
    task_name = os.getenv("TASK_NAME")
    if not task_name:
        print("ERROR: TASK_NAME env var is required. Options: extract_components, thermal_simulation")
        sys.exit(1)

    user_input = os.getenv("USER_INPUT")

    # Load input
    if user_input and isinstance(user_input, str):
        user_input = json.loads(user_input)
        print("user_input (from env):::", user_input)
    else:
        print("ERROR: USER_INPUT env var not found")
        sys.exit(1)

    if task_name == "extract_components":
        Collection_name = "thermal_simulation"
        try:
            print("====== COMPONENT EXTRACTION ==========")
            experiment_id = user_input.get("experiment_id", user_input.get("board_name", "unknown"))
            u_id = user_input["user_id"]
            pcb_board = user_input.get("Pcb_Board_File") # May be provided in Phase 1 only

            BASE_LOCAL_DIR = "./DATA/app/data"
            os.makedirs(BASE_LOCAL_DIR, exist_ok=True)
            exp_dir = os.path.join(BASE_LOCAL_DIR, experiment_id)
            os.makedirs(exp_dir, exist_ok=True)
            pcb_board_local = os.path.join(exp_dir, "pcb_board.kicad_pcb")

            # Download PCB
            stage_input_file(pcb_board, pcb_board_local, download_from_storage)
            print("PCB downloaded successfully")

            # Orchestrated Extraction
            print("Running orchestrated extraction...")
            orchestrator.extract_components(Path(exp_dir))
            component_list_path = os.path.join(exp_dir, "component_list.json")
            print("Component list path:", component_list_path)
            if not os.path.exists(component_list_path):
                print("Component list not found")
                sys.exit(1)
            # Upload results
            save_path = f"users/{u_id}/thermal_simulation/{Collection_name}/{experiment_id}/component_list.json"
            upload_to_storage(component_list_path, save_path)
            print(f"Uploaded component list: {save_path}")
            # with open(component_list_path, 'r') as f:
            #     extracted_list = json.load(f)

            out_dict = {
                "datainfo": {
                    "data_paths": save_path
                },
            }
            status="completed"
            upload_db_main(out_dict, Collection_name, experiment_id, status)

            print("completed")
            print("BLTZ-200")

        except Exception:
            msg = traceback.format_exc()
            print(msg)
            out_dict = {"message": msg}
            status="Failed"
            upload_db_main(out_dict, Collection_name, experiment_id, status)
            print("failed")
            print("BLTZ-1000")

    elif task_name == "thermal_simulation":
        Collection_name = "thermal_simulation"
        try:
            # ---------------------------
            # Experiment metadata
            # ---------------------------
            experiment_id = user_input.get("experiment_id", user_input.get("board_name", "unknown"))
            experiment_id = "_".join(experiment_id.split())
            print(f"Experiment ID: {experiment_id}")

            u_id = user_input["user_id"]

            
            # Inputs: File path OR direct objects
            power_map_file = user_input.get("power_map_file") or user_input.get("Power_Map_File")
            pcb_board = user_input.get("Pcb_Board_File")

            # ---------------------------
            # Local workspace 
            # ---------------------------
            BASE_LOCAL_DIR = "./DATA/app/data"
            os.makedirs(BASE_LOCAL_DIR, exist_ok=True)

            # Flattened structure: Use BASE_LOCAL_DIR directly
            exp_dir = os.path.join(BASE_LOCAL_DIR, experiment_id)
            os.makedirs(exp_dir,exist_ok=True)
        
            power_map_local = os.path.join(exp_dir, "power_map.json")
            pcb_board_local = os.path.join(exp_dir, "pcb_board.kicad_pcb")

            # ---------------------------
            # Download inputs
            # ---------------------------
            # PCB file should already be present from Phase 1 (extract_components).
            # Only download if missing AND a storage path was explicitly provided.
            if not os.path.exists(pcb_board_local):
                if pcb_board:
                    print(f"PCB not found locally. Downloading from storage: {pcb_board}")
                    stage_input_file(pcb_board, pcb_board_local, download_from_storage)
                else:
                    print(f"ERROR: PCB file not found at {pcb_board_local} and no Pcb_Board_File provided.")
                    print("Please run extract_components first, or provide Pcb_Board_File in input.")
                    raise FileNotFoundError(f"PCB file missing at {pcb_board_local}")
            else:
                print(f"PCB found locally from Phase 1: {pcb_board_local}")

            if power_map_file:
                stage_input_file(power_map_file, power_map_local, download_from_storage)
            else:
                print("ERROR: No power map provided")
                raise ValueError("power_map_file is required for thermal simulation")

            print("Inputs downloaded successfully")

            # ---------------------------
            # Run thermal solver via Orchestrator
            # ---------------------------
            # Pass dynamic inputs to thermal function
            # Orchestration
            out_paths = orchestrator.run_simulation(
                Path(exp_dir)
            )

            if not out_paths or not isinstance(out_paths, (list, tuple)):
                raise RuntimeError("Thermal solver returned no output paths")

            print("Thermal outputs:", out_paths)

            # ---------------------------

            # Zipping
            zip_path = "./results/simulation.zip"
            os.makedirs(os.path.dirname(zip_path), exist_ok=True)

            with zipfile.ZipFile(zip_path, "w") as zipf:
                for file in out_paths:
                    if os.path.exists(file):
                        # Ensure we include filename in zip correctly
                        zipf.write(file, os.path.basename(file))
                    else:
                        print(f"[WARN] Output file missing: {file}")

            print(f"Zipped outputs to: {zip_path}")
            # ---------------------------
            # Upload ZIP
            # ---------------------------
            save_path = f"users/{u_id}/thermal_simulation/{Collection_name}/{experiment_id}/simulation.zip"
            upload_to_storage(zip_path, save_path)

            print(f"Uploaded: {save_path}")

            # ---------------------------
            # DB update
            # ---------------------------
            out_dict = {
                "datainfo": {
                    "data_paths": save_path,
                    "final_status":"completed"
                }
            }
            status="completed"
            upload_db_main(out_dict,Collection_name, experiment_id, status)

            print(" final_status completed")
            print("BLTZ-200")

        except Exception:
            msg = traceback.format_exc()
            print(msg)

            out_dict = {
                "message": msg,
                "final_status": "failed"
            }
            status="Failed"
            upload_db_main(out_dict, Collection_name, experiment_id, status)

            print("final_status failed")
            print("BLTZ-1000")
