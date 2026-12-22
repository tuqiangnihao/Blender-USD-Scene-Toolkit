"""Build the Blender add-on archive without including caches or local files."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
package = root / "src" / "usd_scene_toolkit"
output = root / "dist" / "usd_scene_toolkit.zip"
output.parent.mkdir(exist_ok=True)
with ZipFile(output, "w", ZIP_DEFLATED) as archive:
    for source in sorted(package.glob("*.py")):
        archive.write(source, source.relative_to(package.parent))
print(output)
