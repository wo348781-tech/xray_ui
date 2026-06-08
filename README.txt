Xray Landmark PySide5 UI

Run:
  D:\xray_landmark_pyside5\run_ui.bat

Default paths:
  Weight root : D:\weight
  Project root: D:\project
  Output      : D:\xray_ui_output

Required Python packages:
  pip install -r D:\xray_landmark_pyside5\requirements_pyside5.txt

Notes:
  - The UI uses D:\weight\runs_roi_head_clahe and D:\weight\runs_roi_chin_clahe.
  - It tries to load kpt_mean_centers.json first.
  - If priors are missing, it computes ROI centers from D:\project\dataset\<task>\<group>\labels.
  - Output includes a landmark preview JPG and a YOLO-pose style TXT label.
