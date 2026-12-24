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

## Run from source

    python -m pip install -r requirements.txt
    python app.py
