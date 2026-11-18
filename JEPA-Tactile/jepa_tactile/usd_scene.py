"""Prepare a physics snapshot for rendering across simulator versions."""
from pxr import Sdf, UsdPhysics


def render_only(stage):
    # Material bindings inside instanced importer prototypes are not reliable
    # across the 5.1/6.0 renderer boundary. Expand them without changing poses.
    expanded = 0
    while True:
        instances = [p for p in stage.Traverse() if p.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
            expanded += 1
    remove = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene) or prim.IsA(UsdPhysics.Joint) or prim.IsA(UsdPhysics.CollisionGroup):
            remove.append(prim.GetPath())
        schemas = prim.GetAppliedSchemas()
        keep = [s for s in schemas if not s.startswith(("Physics", "Physx"))]
        if keep != schemas:
            prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(keep))
    for path in sorted(remove, key=lambda p: len(str(p)), reverse=True):
        stage.RemovePrim(path)
    stage.RemovePrim("/World/Probe")
    return expanded
