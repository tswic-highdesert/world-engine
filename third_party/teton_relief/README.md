# Teton relief

United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data courtesy of the U.S. Geological Survey. The source tiles are distributed by the Mapzen Terrain Tiles project through the AWS Open Data Registry.

The bundled 768 × 768 PGM mosaics nine Terrarium tiles at zoom 13, columns 1573–1575 and rows 2985–2987. The original samples encode elevation as `256 * red + green + blue / 256 - 32768` metres. The PGM stores the nearest whole metre as a big-endian 16-bit value. Source elevations in the patch range from 2,052 to 4,194 m.

The engine rotates and rescales the relief, cuts a western pass and joins it to a fictional shoreline. The resulting coast is original scene geography.

- [Dataset](https://registry.opendata.aws/terrain-tiles/)
- [Source tile example](https://s3.amazonaws.com/elevation-tiles-prod/terrarium/13/1574/2986.png)
- [Source attribution and license details](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)
