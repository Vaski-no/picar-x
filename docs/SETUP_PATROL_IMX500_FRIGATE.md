# PiCar-X IMX500 Home Patrol + Dreame X60 Ultra Map + Frigate (Coral) Setup Guide

This branch (`feat/imx500-patrol-dreame-ha`) adds an autonomous home patrol and search-and-find stack tailored for:
- **Raspberry Pi 4B** on PiCar-X
- **Raspberry Pi AI Camera (Sony IMX500)** running on-sensor `YOLO11n` (bypassing `vilib`)
- **Dreame X60 Ultra** map & room geometry synced from Home Assistant (`camera.goomba_map`)
- **Frigate NVR + Google Coral USB** on Home Assistant OS for household face recognition and secondary object detection

---

## 1. Physical Mounting of the Raspberry Pi AI Camera (Pi 4B)
- Use the **15-pin 200 mm ribbon cable** included with the Raspberry Pi AI Camera (the 22-pin cable is only for Pi 5).
- Because the IMX500 lens housing is deeper (`11.9 mm`) than the stock V1/V2 module, mount the AI Camera on the **front face** of the PiCar-X pan-tilt head plate using M2 nylon spacers/standoffs (or enlarge/3D-print the cutout).
- Leave a gentle S-loop in the ribbon cable so full pan (`-90°..+90°`) and tilt (`-35°..+65°`) never pull on the CSI latch.

---

## 2. Raspberry Pi 4B Software Prerequisites (Raspberry Pi OS 64-bit + SunFounder 2.1.x)

Install the IMX500 firmware and system camera packages:
```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y imx500-all python3-picamera2 python3-opencv python3-pil
sudo reboot
```

Verify the IMX500 sensor and models after reboot:
```bash
ls /usr/share/imx500-models/
rpicam-hello --list-cameras
```
*(First time an `.rpk` model uploads to the IMX500 over I2C, firmware loading takes ~1–3 minutes; subsequent boots reuse the RP2040 cache and start in seconds.)*

Ensure SunFounder's `robot-hat` **2.5.x** is installed (required by PiCar-X `2.1.x`), then install `picar-x` + `picarx_patrol` via `pyproject.toml`:
```bash
# If you haven't upgraded robot-hat to 2.5.x yet:
# git clone --depth 1 -b 2.5.x https://github.com/sunfounder/robot-hat.git
# cd robot-hat && sudo python3 install.py

cd ~/picar-x
sudo pip3 install . --break-system-packages --no-build-isolation
pip3 install --break-system-packages -r picarx_patrol/requirements.txt
```
*(Note: You do **not** need `vilib` to run `picarx_patrol`—`VisionService` talks directly to `Picamera2` + `IMX500`. If you want offline spoken alerts via SunFounder 2.1.x's local Piper TTS, set `ENABLE_TTS=true` in `.env`.)*

---

## 3. Configure `.env` (Home Assistant Token + MQTT)

1. In Home Assistant: click your **Profile (bottom-left) → Security → Long-Lived Access Tokens → Create Token**.
2. Copy the example config on the Pi 4B:
   ```bash
   cp picarx_patrol/.env.example picarx_patrol/.env
   nano picarx_patrol/.env
   ```
3. Fill in `HA_URL`, `HA_TOKEN`, `MQTT_HOST`, `MQTT_USERNAME`, `MQTT_PASSWORD` (and optionally `OPENAI_API_KEY` for non-COCO items like keys/glasses).
4. Test syncing Goomba's Dreame X60 Ultra map:
   ```bash
   python3 -m picarx_patrol.main --sync-map-only
   ```
   This saves `data/patrol_map_preview.png` and automatically skips no-go rooms (`Balcony`, `Bathroom`) while activating `Living Room`, `Hallway`, `Kitchen`, `Master Bedroom`, and `Secondary Bedroom`.

---

## 4. Enable Frigate + Google Coral Face Recognition on Home Assistant

1. Merge [`config/frigate_picarx.yml`](../config/frigate_picarx.yml) into your Frigate add-on `config.yml`, replacing `<PICARX_IP>`, `<MQTT_USER>`, and `<MQTT_PASSWORD>`.
2. Start the Frigate add-on and verify your Coral USB detector is active under **System Metrics**.
3. Open **Frigate UI → Face Library**, add household members' names, and upload 3–5 clear photos per person.
4. When PiCar-X patrols, Frigate pulls the clean stream from `http://<PICARX_IP>:9000/mjpg`, runs Coral detection + face recognition, and publishes recognized names on `frigate/tracked_object_update` and `frigate/events`. PiCar-X listens to both topics automatically!

---

## 5. Optional: Print AprilTags for Exact Room Localization

PiCar-X works immediately without tags (using ultrasonic + cliff safety + pan/tilt sweeps), and adding small ~5 cm baseboard AprilTags lets it snap its exact `(x, y)` onto Goomba's Dreame map:

```bash
python3 scripts/generate_apriltags.py --map-json data/dreame_map_attributes.json
```
Print the generated PNGs in `data/apriltags/` at ~5 cm × 5 cm and stick them low (~10–15 cm off the floor) near each room's doorway or baseboard.

---

## 6. Run & Autostart on Boot

Dry-run simulation test (safe on a desk, no motors):
```bash
python3 -m picarx_patrol.main --simulate --no-mqtt
```

Live run on the PiCar-X:
```bash
sudo python3 -m picarx_patrol.main
```

Install as a boot service:
```bash
sudo cp config/picarx-patrol.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now picarx-patrol.service
```

### Home Assistant Entities Auto-Created via MQTT Discovery
- **`select.picar_x_patrol_patrol_mode`**: `idle`, `patrol_all`, `patrol_room`, `search_and_find`, `follow_person`, `manual`
- **`select.picar_x_patrol_target_room`**: `Living Room`, `Hallway`, `Kitchen`, `Master Bedroom`, `Secondary Bedroom`
- **`text.picar_x_patrol_search_target`**: Type any object or person name (`mobil`, `cat`, `Erik`, `keys`) to immediately launch a search
- **`button.picar_x_patrol_emergency_stop`** & **`button.picar_x_patrol_sync_goomba_map`**
- **`sensor.picar_x_patrol_current_room`**, **`sensor.picar_x_patrol_last_sighting`** (with full household sightings history in attributes)
- **`camera.picar_x_patrol_patrol_map_overlay`** (live Goomba floorplan with PiCar-X + sighting pins) & **`camera.picar_x_patrol_last_found_snapshot`**

### Norwegian & English Voice Commands (`picarx/stt`)
- `"Patruljer leiligheten"` / `"Patrol"`
- `"Sjekk kjøkkenet"` / `"Patruljer stua"` / `"Check kitchen"`
- `"Finn mobilen"` / `"Hvor er katten"` / `"Finn [Navn]"`
- `"Følg meg"` / `"Follow me"`
- `"Stopp"` / `"Stop"`
