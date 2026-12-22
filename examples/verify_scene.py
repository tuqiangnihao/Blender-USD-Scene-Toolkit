"""Check a local, self-contained USD scene and optionally the wafer demo contract."""
import argparse
from collections import Counter
import math
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, wafer=False):
    stage = Usd.Stage.Open(str(path))
    check(stage and not stage.GetCompositionErrors(), f"Composition failed: {path}")
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    check(not unresolved, f"Missing dependencies: {unresolved}")
    for file in [layer.realPath for layer in layers] + list(assets):
        check(file and Path(file).is_file() and Path(file).resolve().is_relative_to(path.parent),
              f"Dependency outside the scene directory or missing: {file}")
    n = Counter(assets=len(set(assets)))
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh):
            n["meshes"] += 1
        if p.IsA(UsdShade.Material):
            n["materials"] += 1
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            n["bodies"] += 1
            if wafer:
                check(not UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get(), str(p))
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            n["roots"] += 1
        if not p.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(p)
        if wafer:
            check(not joint.GetJointEnabledAttr().Get(), f"Enabled joint: {p}")
        if p.IsA(UsdPhysics.FixedJoint):
            n["fixed"] += 1
            continue
        linear = p.IsA(UsdPhysics.PrismaticJoint)
        if not linear and not p.IsA(UsdPhysics.RevoluteJoint):
            continue
        channel = "linear" if linear else "angular"
        n[channel] += 1
        if not wafer:
            continue
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            targets = rel.GetTargets()
            check(len(targets) == 1 and stage.GetPrimAtPath(targets[0]), str(rel))
        body = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
        op = "translate" if linear else "orient"
        playback = body.GetAttribute(f"xformOp:{op}:jointPlayback")
        state = p.GetAttribute(f"state:{channel}:physics:position")
        times = state.GetTimeSamples() if state else []
        check(times and playback and times == playback.GetTimeSamples(), f"Timing mismatch: {p}")
        values = [state.Get(t) for t in times]
        check(all(map(math.isfinite, values)), f"Invalid position: {p}")
        if linear:
            slide = UsdPhysics.PrismaticJoint(p)
            lo, hi = slide.GetLowerLimitAttr().Get(), slide.GetUpperLimitAttr().Get()
            check(math.isfinite(lo) and math.isfinite(hi) and lo - 1e-5 <= min(values)
                  and max(values) <= hi + 1e-5, f"Invalid travel: {p}")
        n["samples"] += len(times)
        print(f"{p.GetName()}  {len(times)} samples  {min(values):.6g} .. {max(values):.6g}")
    print(path.name, dict(n))
    if wafer:
        expected = dict(assets=17, meshes=507, materials=20, bodies=17, roots=3,
                        fixed=3, linear=7, angular=7, samples=1278)
        check(dict(n) == expected, f"Expected {expected}")
        check((stage.GetStartTimeCode(), stage.GetEndTimeCode(),
               stage.GetTimeCodesPerSecond()) == (1, 464, 25), "Unexpected time range")
        check(UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1,
              "Expected Z up and meters")
    print("OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--wafer", action="store_true", help="Check the v1 wafer example")
    args = parser.parse_args()
    verify(args.scene.resolve(strict=True), args.wafer)
