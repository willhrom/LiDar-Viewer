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

## 3D room scan: spin it smoothly (easiest)

1. Fix the lidar on its side on something that spins smoothly, like a lazy Susan, with its spinning
   face vertical and its middle over the center. Put a bit of tape on the stand and one on the table
   so you can tell when it has gone all the way round.
2. Leave enough loose cable for a bit more than one full circle. Unwind it between scans.
3. Connect the lidar, open **3D room scan**, choose **Spin it smoothly by hand** and click
   **Start scan**.
4. Get it turning slowly counterclockwise, then press **Space**.
5. Keep pace with the dial, about one minute per circle. Go a little past one full circle, then
   press **Space** again.

The app works out how fast it was turning, and which way is up, from the scan itself. Evenness
matters more than the exact speed: jerky turning makes walls look wavy.

## 3D room scan: step by step

You need something that rotates smoothly (a lazy Susan, a swivel stand) and `angle-guide.pdf`.

1. Print `angle-guide.pdf` and tape it to the table. The guide stays still.
2. Center the turning stand over the cross in the middle of the guide.
3. Fix the lidar on its side on the stand, so its spinning face is vertical. Put its scan plane as
   close to the center as you can. Leave slack in the cable for half a turn.
4. Fix a pointer to the stand that reaches the marks, and line it up with 0.
5. Connect the lidar, open **3D room scan**, choose **Turn by hand, step by step** and click **Start scan**.
6. Turn to the angle shown, let go, press **Space** and wait for the beep. Repeat to the end.

**Redo last** goes back one slice. **Stop** keeps what you have so far. Start with 10 degree steps
to check the setup, then use 3 degree steps for a decent scan. Stand in the same place for every
capture, or below the lidar's view, because it will record you too.

## 3D room scan with an Arduino and servo

You need an Arduino Uno R4, a 180-degree servo and a separate 5 V supply for the servo.
Set **How will the lidar turn?** to **Arduino and servo**.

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

**Scanning**: connect the lidar, open the **3D room scan** tab, pick the Arduino's port and click
**Start scan**. Keep hands and cables clear, because the servo can jump when it first moves.

## Adjusting the result (no rescan needed)

- Floor isn't at the bottom, or is tilted: change **Rotate slices**, in 90 degree jumps first.
- Room is mirrored: tick **Un-mirror the room**.
- Walls don't meet or look doubled: change **Axis offset**.
- The mount shows up in the middle: raise **Ignore within**.
- Can't see inside: drag **Hide the top**.

The `.ply` file is in metres and opens in CloudCompare or MeshLab.

## Run from source

    python -m pip install -r requirements.txt
    python app.py
