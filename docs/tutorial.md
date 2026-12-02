# BlenderGIS tutorial: install, update, import a QGIS project

This walks through installing BlenderGIS from its extension repository, keeping it up to date, and bringing a QGIS project (LiDAR point cloud, vector layer and aerial imagery basemap) into Blender.

Requires Blender 4.3 or newer. The screenshots are from Blender 5.3 on macOS: menus are the same on Windows and Linux.

- [1. Allow online access](#1-allow-online-access)
- [2. Add the BlenderGIS repository](#2-add-the-blendergis-repository)
- [3. Install BlenderGIS](#3-install-blendergis)
- [4. Update BlenderGIS](#4-update-blendergis)
- [5. Import a QGIS project](#5-import-a-qgis-project)
- [6. Choose the basemap region](#6-choose-the-basemap-region)
- [7. Explore the result](#7-explore-the-result)

## 1. Allow online access

Blender needs network access to read the repository and download basemap tiles.

Open *Edit > Preferences*, go to *System*, and in the *Network* panel tick **Allow Online Access**.

![Preferences, System section, with Allow Online Access ticked](images/tutorial/01-online-access.png)

## 2. Add the BlenderGIS repository

Go to *Get Extensions*, click **Repositories** at the top right, then the **+** button and choose **Add Remote Repository**.

![Repositories popover, the + button adds a repository](images/tutorial/02-repositories.png)

Paste this URL:

```
https://github.com/mnmly/BlenderGIS/releases/latest/download/index.json
```

Tick **Check for Updates on Startup** (it is off by default, without it new releases are not shown), then click **Create**. The repository appears as *github.com* in the list.

![Add New Extension Repository dialog with the BlenderGIS URL](images/tutorial/03-add-repository.png)

## 3. Install BlenderGIS

Search *BlenderGIS* in *Get Extensions* and click **Install**. Blender picks the build for your platform (Windows, macOS Intel or Apple Silicon, Linux), with all its Python dependencies.

![BlenderGIS listed in Get Extensions with its Install button](images/tutorial/04-install.png)

Already installed BlenderGIS from a zip with *Install from Disk*? Uninstall it first, restart Blender, then install it from the repository: only extensions installed from a repository get updates.

## 4. Update BlenderGIS

When a new release is out, *Get Extensions* shows the new version next to BlenderGIS: click **Update** (or *Update All*).

![An update from 2.3.1 to 2.3.2 offered in Get Extensions](images/tutorial/05-update.png)

**Restart Blender after updating.** The update can replace the bundled libraries (pyproj, GDAL) while the old ones are still loaded: coordinate reprojections fail, or Blender can crash, until Blender is restarted. The same goes for reinstalling BlenderGIS, or disabling and enabling it again. Since 2.3.3, BlenderGIS detects it and shows *Restart Blender to finish installing BlenderGIS*, and its menu reads *GIS: restart*.

## 5. Import a QGIS project

The BlenderGIS tools are in the **GIS** menu of the 3D viewport header, and in the **GIS** tab of the sidebar (*N*).

Choose *GIS > Import > QGIS project (.qgs .qgz)* and select the project file.

![GIS menu, Import submenu, QGIS project entry](images/tutorial/06-gis-import-menu.png)

The dialog lists the layers of the project. The layers visible in QGIS are selected; unsupported layers are greyed out with the reason. The scene takes the CRS of the project, or the UTM zone of the map view when the project CRS is in degrees, like EPSG:4326 (in an already georeferenced scene, the layers are reprojected to its CRS instead). Click **OK**.

![Import QGIS project dialog listing a shapefile, a point cloud and a web basemap](images/tutorial/07-select-layers.png)

## 6. Choose the basemap region

When web basemap (XYZ) layers are selected, the **Basemap region** dialog opens before importing. It sets which area of the basemap is downloaded:

- **QGIS map view**: the area the QGIS map window showed when the project was last saved.
- **Selected layers**: the extent of the other selected layers, e.g. the LiDAR tile.
- **Custom**: type the bounds in the project CRS. Editing any bound switches to Custom.

The preview shows the region (orange outline) and the tiles that will be downloaded (bright area: tiles are whole, so it is larger than the region, especially when the basemap has no finer zoom level, like the USGS imagery here which stops at zoom 16). Below, the size of the region and, for each basemap, the zoom level and tile count. *Basemap size* is the maximum size in pixels of the downloaded image: larger means a sharper basemap and more tiles. After *Import*, the tiles download in the background: Blender stays usable, the status bar shows the progress and *Esc* cancels the import. The layers are imported once the download is done. If the basemap server cannot be reached, the preview and the import say so instead of showing a grey image.

Blender does not redraw dialogs on its own: move the mouse over the dialog to show the preview once it is downloaded.

![Basemap region dialog with the QGIS map view preset and its map preview](images/tutorial/08-basemap-region.jpg)

With *Selected layers*, the basemap covers the LiDAR tile:

![Basemap region dialog with the Selected layers preset](images/tutorial/09-region-selected-layers.jpg)

Click **Import**.

## 7. Explore the result

The layers are imported in a collection named after the project, with sub collections for the QGIS groups. The basemap is draped on a plane under the other layers (switch the viewport to *Material Preview* to see it).

Select the point cloud and open the **GIS** tab of the sidebar: the *Point Cloud* panel colors the points by RGB, elevation, intensity, classification or any other attribute, and sets the point size. The *Geoscene* panel shows the scene CRS and origin.

![Imported LiDAR point cloud colored by elevation over the satellite basemap, with the GIS sidebar tab](images/tutorial/10-result.jpg)

### Clip and section the point cloud

With the point cloud selected, the *Clip and Section* panel of the **GIS** tab works on any point cloud, also ones not imported by BlenderGIS. Click **Add clip and section**, then:

- **Clip by**: a closed mesh (e.g. a cube placed over a building). The points inside it are removed, or only those are kept with **Keep inside**.
- **Add section helper**: adds a square empty, parented to the point cloud, through its center. Only the points within **Thickness** of its plane are shown: rotate (`R`) or move (`G`) the empty to sweep a vertical or horizontal section through the cloud.

With several point clouds selected, such as neighbouring LiDAR tiles, the point size and the clip and section settings are set on all of them: pick the same clip mesh or section helper to cut through all the tiles at once.

### Exaggerate the relief

**Height scale**, under *Point size* in the *Point Cloud* panel, stretches the points vertically from elevation 0: at 3, a point 30 m high is drawn at 90 m. Use it when the relief is small compared with the area, e.g. a city a few tens of metres above sea level. Colors by *Elevation* still use the true heights, so the *Min* / *Max* range stays in real metres. Like the point size, it applies to all the selected point clouds.

## 8. Elevation data: terrain or point cloud

A raster of elevations (DEM, DSM, DTM: one value in metres per pixel) can become 3D. In the QGIS import dialog, each raster layer has a menu at the end of its row:

- **Image**: the raster on a flat plane, like an orthophoto.
- **Terrain**: a mesh displaced by the elevations.
- **Point cloud**: a point per pixel at its elevation, a regular BlenderGIS point cloud (colors, clip and section, height scale). Above 4 million pixels, a regular subset of them is kept.

Layers whose name or file name looks like elevation data (*DEM*, *DSM*, *DTM*, *SRTM*, *elevation*, *height*, *terrain*…) or that QGIS draws as hillshade start on *Terrain*; the others on *Image*.

Web basemaps (XYZ tiles, Google Earth Engine layers) are always images: their tiles are colored pictures, not elevations. To use such a layer as a terrain, export it from QGIS as a GeoTIFF first. For an Earth Engine layer, use the Earth Engine plugin's *Export Image to GeoTIFF* with a *Scale* close to the data's resolution (e.g. 15 to 30 m, not the default 1000 m) and the scene CRS as *Projection*, then add the GeoTIFF to the QGIS project or import it with *GIS > Import > Georeferenced raster* (mode *DEM as displacement texture*).

### The Terrain panel

Select a terrain and open the **GIS** tab of the sidebar: the **Terrain** panel shows

- **Drape raster**: pick a raster of the scene (an orthophoto, a basemap, another exported layer) to project it on the terrain from above. Its material is copied, so nodes added to it, like a color range, come along. Its flat plane is hidden, since it would cut through the relief. With several terrains selected, it is draped on all of them.
- **Height scale**: exaggerates the relief (the strength of the displacement, 1 is true scale).
- **Detail (viewport / render)**: the subdivision levels of the terrain mesh. Higher shows more of the DEM's detail, and is slower.

*Colorize points from raster* (*GIS > Object*) drapes terrains too, when they are part of the selection.

### Rasters of values, like a DEM shown in color

A raster exported with values rather than colors (elevations, or several bands of data) shows white or flat in Blender, which reads 0 to 1 as black to white. In the raster's material, set the *Image Texture* color space to **Non-Color**, then add a **Map Range** node (*Vector* type, *Clamp* on) between the image and the shader, with *From Min* / *From Max* set to the range QGIS displays, and a **Gamma** node of 2.2 after it to match the colors QGIS shows.

### Where the basemap images are saved

Each basemap is saved as an image (PNG, with a `.wld` world file) in a **basemaps** folder next to the `.blend` file, and linked from there. Before the `.blend` file is saved for the first time, they are kept in the BlenderGIS cache folder, and copied to the basemaps folder when you save (also on *Save As* to another folder). Keep the basemaps folder with the `.blend` file when moving or sharing a project, or use *File > External Data > Pack Resources* to store the images inside the `.blend` file (*Colorize points from raster* needs them as files: unpack them first).

---

Example data: [USGS 3DEP](https://www.usgs.gov/3d-elevation-program) LiDAR (ARRA Golden Gate 2010) and [USGS National Map](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) orthoimagery, both public domain. To use the same basemap in QGIS, add an *XYZ Tiles* connection with the URL `https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}` and a maximum zoom level of 16.
