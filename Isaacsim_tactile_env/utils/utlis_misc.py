import os

import xml.etree.ElementTree as ET

def _parse_elastomer_origins(urdf_path: str) -> dict:
    """Return ``{"left": (xyz, rpy), "right": (xyz, rpy)}`` from URDF elastomer joints."""
    urdf_path = os.path.expanduser(str(urdf_path))
    if not os.path.isfile(urdf_path):
        raise FileNotFoundError(urdf_path)

    out = {}
    for joint in ET.parse(urdf_path).getroot().findall("joint"):
        name = joint.get("name", "").lower()
        if "elastomer_joint_left" in name:
            key = "left"
        elif "elastomer_joint_right" in name:
            key = "right"
        else:
            continue

        origin = joint.find("origin")
        if origin is None:
            continue
        try:
            xyz = tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
            rpy = tuple(float(v) for v in origin.get("rpy", "0 0 0").split())
            if len(xyz) != 3 or len(rpy) != 3:
                continue
        except (ValueError, TypeError):
            continue

        out[key] = (xyz, rpy)
        if len(out) == 2:
            break

    missing = {"left", "right"} - out.keys()
    if missing:
        raise RuntimeError(f"Missing elastomer joint origins in URDF: {sorted(missing)}")
    return out


def _infer_arm(link_path: str) -> str | None:
    lp = link_path.lower()
    if "left_arm_" in lp or "/left/" in lp:
        return "left"
    if "right_arm_" in lp or "/right/" in lp:
        return "right"
    return None


def _infer_finger(link_path: str) -> str | None:
    lp = link_path.lower()
    if "elastomer_left" in lp or "_left_finger_link" in lp:
        return "left_finger"
    if "elastomer_right" in lp or "_right_finger_link" in lp:
        return "right_finger"
    return None


def _sensor_slot(link_path: str) -> int | None:
    """Canonical slot: 0=L/L, 1=L/R, 2=R/L, 3=R/R."""
    arm, finger = _infer_arm(link_path), _infer_finger(link_path)
    if arm is None or finger is None:
        return None
    return (0 if arm == "left" else 2) + (0 if finger == "left_finger" else 1)


def _sanitize_urdf_names(urdf_path: str, out_dir: str) -> str:
    """Write a copy of the URDF with '/' in link and joint names replaced by '_'.

    Isaac Sim 6's URDF importer turns names such as ``left/waist`` into encoded USD tokens
    (``tn__leftwaist_eE``). The importer in Isaac Sim 5 produced ``left_waist``; renaming before the import
    keeps those names, so the dataset joint order, the IK and the elastomer lookups work unchanged.
    Relative mesh paths are made absolute, since the copy lives in ``out_dir``, and references to materials that
    are never defined are dropped.
    """
    urdf_path = os.path.abspath(os.path.expanduser(str(urdf_path)))
    base = os.path.dirname(urdf_path)
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    # A visual may name a material that is never defined (``interbotix_black`` is commented out here).
    # Isaac Sim 5 ignored such references; Isaac Sim 6 makes a see-through material, so drop them.
    defined = {m.get("name") for m in root.iter("material") if len(m)}
    for visual in root.iter("visual"):
        for m in list(visual.findall("material")):
            if len(m) == 0 and m.get("name") not in defined:
                visual.remove(m)
    for el in root.iter():
        attr = {"link": "name", "joint": "name", "parent": "link", "child": "link", "mimic": "joint"}.get(el.tag)
        if attr and el.get(attr) and "/" in el.get(attr):
            el.set(attr, el.get(attr).replace("/", "_"))
        if el.tag == "mesh":
            fn = el.get("filename", "")
            if fn and "://" not in fn and not os.path.isabs(fn):
                el.set("filename", os.path.join(base, fn))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(urdf_path))
    tree.write(out)
    return out


def _clear_previous_conversion(out_dir: str, name: str) -> None:
    """Delete earlier URDF conversions of ``name`` in ``out_dir`` before a forced re-conversion.

    Isaac Sim 6's importer never overwrites: it writes ``name_1``, ``name_2``, ... next to an existing ``name``.
    """
    import re
    import shutil

    if not os.path.isdir(out_dir):
        return
    for entry in os.listdir(out_dir):
        path = os.path.join(out_dir, entry)
        if os.path.isdir(path) and re.fullmatch(re.escape(name) + r"(_\d+)?", entry):
            shutil.rmtree(path, ignore_errors=True)
