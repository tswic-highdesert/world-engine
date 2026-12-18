# Sound bank

The [ten CC0 cues](LICENSES.md) ship as mono WAV files. The original ridge wind loop comes from [filtered noise](../../scripts/ridge_wind.py). The engine can synthesize missing effects. The [manifest](sfx_manifest.json) also describes optional takes, which are excluded from this release.

To check the inventory offline, run `python3 scripts/generate_sfx_elevenlabs.py --dry-run` from the project root. To recreate the masters, install FFmpeg and pass each source archive to the same script with `--import-cc0 path/to/archive.zip`. The importer verifies the archive and member hashes.
