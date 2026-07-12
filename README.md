# moonmatch

Automatically align historical lunar images with modern LRO data using computer vision and photogrammetry.

This is the start of a Lunar Orbiter georeferencing tool: load an old frame, enhance it, find crater-like features, register it against modern lunar reference data, then click suspicious features to estimate latitude and longitude.

## Project layout

```text
LunarGeoreferencer/
|-- data/
|   |-- lunar_orbiter/
|   |-- lroc/
|   `-- lola/
|-- src/
|   |-- main.py
|   |-- preprocess.py
|   |-- crater_detection.py
|   |-- feature_matching.py
|   |-- geometry.py
|   |-- renderer.py
|   `-- ui.py
|-- output/
`-- requirements.txt
```

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.main data\lunar_orbiter\your-image.jpg --raw-view
```

If PowerShell blocks activation, call the virtualenv Python directly:

```powershell
.\.venv\Scripts\python.exe -m src.main data\lunar_orbiter\your-image.jpg --raw-view
```

## Rough frame metadata locator

For LPI frame `3084`, you can skip the reference map and use the catalog metadata as an approximate locator:

```powershell
.\.venv\Scripts\python.exe -m src.main data\lunar_orbiter\3084_med.jpg --raw-view --frame 3084
```

This treats the principal point as the image center and reports an approximate coordinate with a rough uncertainty estimate. It is useful for getting into the right neighborhood quickly, but crater control points are still needed for a defensible final result.

## Manual crater matching

For better geolocation, use large distinctive crater landmarks. Prepare a modern/reference lunar image crop where you know the longitude and latitude bounds, then create a registration:

```powershell
.\.venv\Scripts\python.exe -m src.main data\lunar_orbiter\3084_med.jpg --raw-view --reference-image data\lroc\reference.png --reference-bounds="-4.0,4.0,-1.0,3.0" --create-registration output\3084_registration.yaml
```

Click the same landmark in this order:

1. Old Lunar Orbiter image.
2. Modern/reference image.

Useful keys:

```text
r = rotate reference
h = flip reference horizontally
v = flip reference vertically
i = invert reference brightness
p = preview fit
s = save registration
u = undo
q = quit
```

Repeat for at least three large craters, preferably six or more spread across the image. Press `p` to preview the alignment before saving.

## Crater overlay experiments

The automatic crater detectors are experimental visual aids. They are not reliable enough to identify the frame location by themselves.

```powershell
.\.venv\Scripts\python.exe -m src.main data\lunar_orbiter\3084_med.jpg --detect-craters --raw-view --crater-detector shadow --crater-min-radius 4 --crater-max-radius 45 --max-craters 180
```

To save an overlay preview without opening the click window:

```powershell
.\.venv\Scripts\python.exe -m src.main data\lunar_orbiter\3084_med.jpg --detect-craters --raw-view --save-preview output\preview.jpg --no-ui
```

## Registration format

The first prototype supports an affine pixel-to-lon/lat registration:

```yaml
type: affine_pixel_to_lonlat
matrix:
  - [0.001, 0.0, -10.0]
  - [0.0, -0.001, 5.0]
```

The matrix maps `[x, y, 1]` pixels to `[longitude, latitude]`. Later versions can replace this with camera-model geometry, LROC image registration, and LOLA elevation lookup.
