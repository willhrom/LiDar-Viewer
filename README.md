# C1 Viewer

A Windows app that shows a live 360° view from a Slamtec RPLIDAR C1. No account needed.

## Get the app

1. Open the **Actions** tab and choose the newest **Build Windows app** run.
2. When it has a green tick, download **C1Viewer-windows** under **Artifacts**.
3. Unzip it and run `C1Viewer.exe`.

To build again, push a change, or choose **Run workflow** in the Actions tab.

The app isn't code-signed, so Windows may show a SmartScreen warning the first time.

## Use it

1. Plug in the lidar with its USB adapter. If no port appears, install the CP210x driver from
   https://waveshare.com/wiki/RPLIDAR_C1 and click **Refresh**.
2. Pick the port and click **Connect**.

- The orange ring marks the nearest object. Point the mouse in a direction to read its distance.
- **Range** changes how far the view reaches.
- **Save CSV** saves the current scan as angles and distances.
- **Demo** shows simulated data, so you can try the app without a lidar.

## 3D scan

You need an Arduino Uno R4, a 180-degree servo and a separate 5 V supply for the servo.

**Wiring**

| Servo wire | Goes to |
|---|---|
| Signal (orange, yellow or white) | Arduino pin 9 |
| Power (red) | + of the separate 5 V supply |
| Ground (brown or black) | - of the 5 V supply, **and** an Arduino GND pin |

Plug both the Arduino and the lidar into the PC by USB.

**Arduino**: open `turntable/turntable.ino` in the Arduino IDE, choose your Uno R4 board, install
the **Servo** library if asked, and upload. Close the Serial Monitor afterwards.

**Mounting**: stand the servo upright with its shaft pointing up. Fix the lidar on its side on top,
so its spinning face is vertical, and put its scan plane as close to the servo's axis as you can.
Leave enough slack in the lidar's cable for half a turn.

**Scanning**: connect the lidar, open the **3D scan** tab, pick the Arduino's port and click
**Start scan**. Keep hands and cables clear, because the servo can jump when it first moves.

**Adjusting the result** (no rescan needed)

- Floor isn't at the bottom, or is tilted: change **Rotate slices**, in 90 degree jumps first.
- Room is mirrored: tick **Un-mirror**.
- Walls don't meet or look doubled: change **Axis offset**.
- The mount shows up in the middle: raise **Ignore within**.
- Can't see inside: drag **Hide the top**.

The `.ply` file is in metres and opens in CloudCompare or MeshLab.

## Run from source

    python -m pip install -r requirements.txt
    python app.py
