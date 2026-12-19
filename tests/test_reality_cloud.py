"""Spatial indexing must not remove or move any scenery."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tsplat.reality import world


def test_spatial_order_matches_interleaved_cells():
    rng = np.random.default_rng(42)
    xyz = rng.integers(0, 65536, size=(291, 3)).astype(float)
    xyz[:2] = [[0] * 3, [65535] * 3]
    scale = np.full_like(xyz, 0.1)
    scale[1, 1] = 0.02
    scale[-1] = [1, 0.01, 0.02]
    order = world.spatial_order(xyz, scale)
    assert order[-1] == len(xyz) - 1
    assert np.array_equal(np.sort(order), np.arange(len(order)))

    def key(point):
        return sum(((int(val) >> b) & 1) << (3 * b + axis) for b in range(16) for axis, val in enumerate(point))

    assert order[:-1].tolist() == sorted(range(len(order) - 1), key=lambda i: key(xyz[i]))
    assert not world.spatial_order(xyz[:0], scale[:0]).size


@pytest.mark.skipif(shutil.which("node") is None, reason="JavaScript reference check requires node")
def test_cluster_sort_matches_per_point_culling(tmp_path):
    """Compare the real viewer's depth order to a direct test of every point."""
    viewer = Path(__file__).resolve().parents[1] / "viewer"
    (tmp_path / "package.json").write_text(json.dumps({"type": "module"}))
    for name in ("three.module.min.js", "three.core.min.js"):
        shutil.copyfile(viewer / "vendor" / "three" / name, tmp_path / name)
    script = (viewer / "cloud.js").read_text().replace('from "three"', 'from "./three.module.min.js"')
    (tmp_path / "cloud.js").write_text(script)
    rng = np.random.default_rng(87)
    for k, n in enumerate((255, 257, 59, 8195)):
        xyz = rng.uniform((-430, -30, -520), (430, 30, 180), size=(n, 3))
        scale = np.exp(rng.uniform(-6, 3, size=(n, 3)))
        order = world.spatial_order(xyz, scale)
        data = world.pack(xyz, scale, np.tile([0, 0, 0, 1], (n, 1)), np.ones((n, 3)), np.full(n, 0.5))
        data[order].tofile(tmp_path / f"part{k}.bin")
    check = """
import {readFileSync} from "fs";
import assert from "assert";
import * as T from "./three.module.min.js";
import {cloud} from "./cloud.js";
const scene=new T.Scene(), camera=new T.PerspectiveCamera(28,16/9,.25,450);
const renderer={getDrawingBufferSize(v){v.set(1920,1080)}};
const blocks=[0,1,2,3].map(i=>new Uint8Array(readFileSync("part"+i+".bin")).buffer);
const rows=blocks.flatMap(b=>Array.from(new Float32Array(b)));
const field=cloud(scene,blocks), mesh=scene.children[0];
let visible=0;
for(let i=0;i<64;i++){
  camera.position.set(Math.sin(i)*43,3.8,Math.cos(i)*132);
  camera.rotation.set(.04*Math.sin(i),i*.25,0);
  camera.fov=i%2 ? 40 : 24;
  camera.updateProjectionMatrix();
  field.update(camera,renderer);
  const m=camera.matrixWorldInverse.elements;
  const sx=1.02/camera.projectionMatrix.elements[0], sy=1.02/camera.projectionMatrix.elements[5];
  const expected=[];
  for(let j=0;j<rows.length;j+=8){
    const x=rows[j], y=rows[j+1], z=rows[j+2], r=rows[j+7];
    const d=-(m[2]*x+m[6]*y+m[10]*z+m[14]);
    if(d<camera.near||d>425)continue;
    if(Math.abs(m[0]*x+m[4]*y+m[8]*z+m[12])>sx*d+r)continue;
    if(Math.abs(m[1]*x+m[5]*y+m[9]*z+m[13])>sy*d+r)continue;
    expected.push([Math.floor(d*154),j/8]);
  }
  expected.sort((a,b)=>b[0]-a[0]);
  const geometry=mesh.geometry;
  const actual=Array.from(geometry.getAttribute("indexInCloud").array.slice(0,geometry.instanceCount));
  assert.deepStrictEqual(actual,expected.map(([,id])=>id));
  visible+=actual.length;
}
assert(visible>1000);
field.dispose();
assert.strictEqual(scene.children.length,0);
"""
    subprocess.run(["node", "--input-type=module"], input=check, text=True, cwd=tmp_path, check=True, timeout=30)
