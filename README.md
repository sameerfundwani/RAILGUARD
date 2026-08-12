# RailGuard 🚆

Railway track safety monitoring system — an ESP32-CAM-based rover that patrols a track segment, detects gaps/obstacles with IR sensors, and flags surface cracks using an OpenCV-based image analysis pipeline. Includes a browser-based control panel for live streaming and manual/auto drive.

## Repo Structure

```
RailGuard/
├── hardware/     # Wiring diagrams, pin connection tables, prototype photos
├── software/     # ESP32-CAM firmware, control panel UI, crack detection script
└── results/      # Dashboard screenshots, sample output report, demo video
```

## Hardware

- **ESP32-CAM** — central controller, Wi-Fi AP mode, onboard camera + flash LED
- **Arduino Uno R3** — motor control, IR sensor input
- **L298N** — dual motor driver
- **2x IR sensors** — track gap/obstacle detection
- **2x Servo motors** — camera pan/tilt
- **7.4V Li-ion battery + UBEC** — power, regulated to 5V

See `hardware/Railguard_block_dig.png` for the full system block diagram and `hardware/Railguard_prototye_circuit.png` for the complete wiring diagram.

## Software

- `Final_ESP32CAM.ino` — ESP32-CAM firmware (Wi-Fi AP, camera streaming, servo pan/tilt, IR-triggered auto-stop)
- `control_panel.html` — browser dashboard for live stream, manual drive, and auto-drive mode
- `crack_detection.py` — OpenCV-based crack detection: isolates dark/low-contrast regions on the track surface, filters out glare, and scores severity (Minor / Moderate / Critical) from contour geometry and pixel intensity contrast. Outputs an annotated HTML report.

## Results

- `results/Railguard_dashboard.jpeg` — live control panel in use
- `results/Railguard_Result.png` — sample crack detection output
- `results/crack_report.html` — full sample detection report
- `results/Railguard_video.mp4` — demo run

## Status

Working prototype, tested on a physical track segment. Crack detection currently uses classical image-processing heuristics (not a trained model) — a natural next step for the project.
