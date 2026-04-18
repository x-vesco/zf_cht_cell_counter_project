import json
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree

def labelme_json_to_svg(
    json_path,
    svg_path=None,
    stroke="red",
    stroke_width=2,
    canvas_from_image=True,
    default_width=1000,
    default_height=1000
):
    """
    Convert LabelMe polygon annotations in a .json file to an SVG outline file.

    Parameters
    ----------
    json_path : str or Path
        Path to LabelMe JSON file.
    svg_path : str or Path or None
        Output SVG path. If None, uses same stem as json_path.
    stroke : str
        SVG stroke color.
    stroke_width : int or float
        Width of polygon outline.
    canvas_from_image : bool
        If True, use imageWidth/imageHeight from LabelMe JSON when available.
    default_width : int
        Fallback canvas width.
    default_height : int
        Fallback canvas height.
    """
    json_path = Path(json_path)
    if svg_path is None:
        svg_path = json_path.with_suffix(".svg")
    else:
        svg_path = Path(svg_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if canvas_from_image and "imageWidth" in data and "imageHeight" in data:
        width = data["imageWidth"]
        height = data["imageHeight"]
    else:
        width = default_width
        height = default_height

    svg = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        version="1.1",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
    )

    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "polygon":
            continue

        points = shape.get("points", [])
        if len(points) < 2:
            continue

        # Convert [[x1,y1], [x2,y2], ...] -> "x1,y1 x2,y2 ..."
        points_str = " ".join(f"{x},{y}" for x, y in points)

        SubElement(
            svg,
            "polygon",
            points=points_str,
            fill="none",
            stroke=stroke,
            **{"stroke-width": str(stroke_width)}
        )

    tree = ElementTree(svg)
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)
    print(f"Saved: {svg_path}")

from pathlib import Path

input_dir =  Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_upd").expanduser()
out_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/prelim_paper_viz/proc_vis/chemscreen/cht_svg").expanduser()
out_dir.mkdir(parents=True, exist_ok=True) 

for json_file in input_dir.glob("*.json"):
    svg_path = out_dir / json_file.with_suffix(".svg").name
    labelme_json_to_svg(json_file, svg_path=svg_path)
