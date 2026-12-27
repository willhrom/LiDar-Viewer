# C1 Viewer

A Windows app for the Slamtec RPLIDAR C1: a live range finder, and a 3D room mapper. No account needed.

## Get the app

1. Open **Releases** on the right side of the project page and download **C1Viewer.exe**.
2. Open it and click **Install** at the top left. That adds it to the Start menu and the desktop.

After that it looks for a newer version by itself and offers **Update and restart**. To remove it, use
**Settings > Apps** in Windows. Your maps stay in `%LOCALAPPDATA%\C1Viewer`.

The app isn't code-signed, so Windows may show a SmartScreen warning the first time. The window is
drawn by Microsoft Edge or Chrome and talks only to the app on your own computer. The app uses the
internet to check GitHub for updates, and for phone alerts if you set them up. Scans are never sent.

If no port appears, install the CP210x driver from https://waveshare.com/wiki/RPLIDAR_C1 and look
again. Choose **Demo room** to try the app without a lidar.

## Range finder

- **Click the chart** to hold a beam in that direction, up to three. Each shows the distance, its
  average and spread, whether something is approaching, and the wall-to-wall distance.
  Two beams also show the gap between the two spots they hit.
- **Proximity alarm** beeps faster as something gets closer than the distance you set.
- **Track movement** learns the still room, then follows whatever moves and shows its speed.
- **Heatmap** shows where movement has happened.
- **Zones and doorways**: drag a box to log when something enters or leaves it, or drag a line
  across a doorway to count people going each way. The log can be saved as a .csv file.
  People who walk close together count as one.
- **Phone alerts** are off until you set them up. They use the free ntfy app and go through
  ntfy.sh on the internet. Anyone who knows your topic can read them, so make it hard to guess.
- **Session** records live readings for up to half an hour, to play back or save.
- **Accuracy**: hold a beam on a wall, measure the same distance with a tape, and type it under the
  beam. The app corrects every reading from then on. Use two or more different distances.
- Scroll to zoom. **Fit** goes back to automatic zoom. **Freeze** holds the picture.

## 3D map

1. Lay the lidar on its side on something that turns smoothly, like a lazy Susan, with its middle
   over the center. Leave loose cable for a bit more than one circle.
2. Open **3D map** and click **Start scan**. The chart should show a side view of the room.
3. Get it turning slowly counterclockwise, press **Space**, and keep pace with the needle.
4. Go a little past one full circle and press **Space** again. Two or three slow circles give more
   slices and finer furniture. One recording can last seven minutes.

It's fine if you push unevenly, or if the turntable rocks or creeps a little: the app works out how
the lidar was turned, tilted and moved at every slice, from the room itself. It uses the ceiling as
its level, so keep that in view. This takes one to two
minutes, and a bar shows how much is left. Hand-spun maps saved by an older version are solved again
when you open them; the file itself only changes if you save.

**Step by step** works with the marks on `angle-guide.pdf` instead of a smooth spin.

**Scan from more than one spot** to fill in what one spot can't see, such as the far side of a couch,
or to cover more rooms. Move the lidar 3 to 6 feet, to where it still sees most of the last scan, and
click **Scan from here**. **Add saved scan** does the same with scans from a map file. The scans are
lined up and then correct each other, which also makes the walls more accurate. If it lands wrong, use **Try next fit** or **Remove last**. **Save map** keeps
everything in one file, with your measurements and planned furniture. The newest map is also kept
automatically: **Open the last map** brings it back after a restart.

To open a saved map, double-click it in File Explorer (once the app is installed), drop it on the
window, or use **Open map or recordings**.

**Tools**: orbit, plan view or walk through it. Measure distance, height, angle and area. **Area** works on
the floor and on walls: the first corner you click decides which. While it's on, every wall shows its
whole area too. Hide the
ceiling or floor with the sliders. **Points** shows every reading. **Clean** drops
stray dots, flattens surfaces and evens out the spacing. **Solid** draws walls, and furniture
in the shape the lidar found, down to about 1 cm. A rough version shows first and the fine one
replaces it after a few seconds. Sides that the lidar couldn't see stay open, so add a scan from
another spot to fill them. Things that moved, like a person
walking by, are left out, and a running ceiling fan leaves a mess, so switch it off. Thin things that
hang from the ceiling, like paper chains, are drawn as strands along the middle of their readings. **Mesh** shows everything as
it was scanned, walls and floor too, and **Solid model** then saves that mesh. A walk is drawn as a plain
floor plan, without furniture.

**Furniture planner**: place real-size furniture, drag it around, and see whether it fits.
**R** turns it and **Delete** removes it.

**Room report** makes a PDF with the floor plan, a picture, every wall's size, your measurements and
planned furniture, and how much paint, flooring and baseboard to expect. Add prices under
**Estimate options** to get a cost. It counts only what the lidar saw, so measure by hand before
you buy anything.

**Compare**: open or scan a room and click **Keep as before**. Later, scan it again and click
**Show changes** to see what appeared and what is gone.

Windows are found automatically. Glass is hard for a lidar, so check them by eye. Doors are not drawn:
a gap in the walls is simply left open.

**Save** gives you a floor plan with dimensions (.svg), a CAD
drawing in metres (.dxf), a scaled model for 3D printing (.stl), a solid model for Blender (.glb), points
for CloudCompare or MeshLab (.ply), the raw recording (.npz) or a picture. Sizes are estimates, good
to several centimetres. Don't use them for anything that has to fit exactly.

If a room looks wrong, open **Fix alignment**: **Un-mirror** if it is flipped, **Axis offset** if
walls are doubled, **Rotate slices** if the floor is tilted.

## Scan an object

The lidar stays still and the object turns. Best for things 4 to 12 inches across, such as vases,
boxes, helmets and plush toys. Expect about half an inch of error and rounded detail.

1. Put the object in the middle of a lazy Susan.
2. Stand a paper towel tube, or something else tall and narrow, near the edge of the lazy Susan.
   It has to be **taller than the object**. The app uses it to time the spin and find the center.
3. Lay the lidar on its side, 1 to 2 feet away, with its **arrow pointing at the middle**. Raise it
   on books to about the height of the object's top.
4. In **3D map**, choose **Object on a turntable** and click **Start scan**. The object should show
   at the top of the chart, at 0 degrees.
5. Turn the lazy Susan steadily, about 25 seconds per circle, for 3 or more circles. Press **Space**.

**3D print** saves it at its real size in millimetres. Shiny, clear and very dark things scan badly.
Handles, holes and hollow insides come out filled in. If a scan fails, **Save these readings** keeps
the data so the problem can be looked into.

## Walk

Maps a whole floor while you carry the lidar, plugged into a laptop.

1. Hold the lidar flat and the right way up, at waist to chest height. Open **Walk** and click
   **Start walking**.
2. Walk slowly through every room, turning gently. Finish where you started.
3. Click **Finish**. The map opens as a floor plan with the walls squared up.
   A long walk can take half a minute to draw.

If it loses its place, go back to a spot it has already seen and wait a moment. A walk only
measures at one height, so wall heights are assumed to be 8 feet.

It ignores the person carrying the lidar, who should stay behind it: keep the arrow pointing the way
you walk. Go through doorways slowly, and pause for a second after picking it up.

When it draws the map, it lines the walls up square and erases anything a beam later passed through:
people, you, and the smear that shows up behind edges. The floor stops at the walls. A row of windows
or posts in line with an outside wall is drawn as wall, unless you walked through it. A slanted wall is kept only if it is long and
solid. Maps saved by older versions are drawn again when you open them.

**Floors**: with a finished walk open, click **Add floor above** or **Add floor below** and walk that
floor too, or use a saved walk. The app lines it up with the others. **Show the whole house** stacks
them, and **Edit this floor** renames, moves or turns one. **Solid model** saves the whole house.

**Show where I am** finds the lidar on a finished map and follows it as you carry it, on any floor.
Hold it flat, at about the height it was mapped at, and take a few steps. Rooms that look alike take a
little longer to tell apart.

## 3D room scan with an Arduino and servo

You need an Arduino Uno R4, a 180-degree servo and a separate 5 V supply for the servo.
Set **How the lidar turns** to **Arduino and servo**.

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

**Scanning**: connect the lidar, open **3D map**, pick the Arduino's port and click
**Start scan**. Keep hands and cables clear, because the servo can jump when it first moves.

When a 3D scan ends, the app works out how the lidar really sat on its stand: how far it leans, how far
it is off the turning axis, and where the turning was uneven. It uses the ceiling, floor and walls as
its ruler, so it works best where a good part of them is in view. Small
servos often stop short of 180 degrees, which leaves a wedge of the room missing. To fill it in,
turn the whole stand a quarter turn and use **Add another**. The two scans are lined up for you.

**More detail**: set **Passes** to two, or click **Fill in between the slices** when a scan is done.
The servo goes across again and stops halfway between the slices it already has, half a degree over
with 1° steps. Leave the lidar where it is. If it gets bumped a little, the new pass is matched to the
first one. The Arduino sketch doesn't need to change.

## Run or change it

    python -m pip install -r requirements.txt
    python app.py

To publish an update, raise `VERSION` in `app.py` and push. GitHub builds and tests it, then releases it,
and installed apps offer it.

`page.py` holds the packed window. To change the window, edit the files in `web/`, then run
`npm install` and `npm run build` there. It uses three.js (MIT) and the Barlow typeface (OFL).
