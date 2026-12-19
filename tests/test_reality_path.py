"""Exercise the playback geometry with the shipped Three.js, including seeks and stops."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="JavaScript reference check requires node")
def test_path_is_parallel_and_only_opacity_fades(tmp_path):
    viewer = Path(__file__).resolve().parents[1] / "viewer"
    (tmp_path / "package.json").write_text('{"type":"module"}')
    for name in ("three.module.min.js", "three.core.min.js"):
        shutil.copyfile(viewer / "vendor" / "three" / name, tmp_path / name)
    script = (viewer / "path.js").read_text().replace('from "three"', 'from "./three.module.min.js"')
    (tmp_path / "path.js").write_text(script)
    check = """
import assert from "node:assert/strict";
import * as T from "./three.module.min.js";
import {ribbon} from "./path.js";
const scene=new T.Scene();
function pose(d,cut=0){
  const q=new T.Quaternion().setFromEuler(new T.Euler(.06,d/41,.04));
  return [41*(Math.cos(d/41)-1),.06*d,-41*Math.sin(d/41),...q.toArray(),d,0,0,0,0,0,0,cut];
}
const route=[pose(0,1),pose(0),pose(0),pose(9),pose(20),pose(25),pose(40,1),pose(50)];
const path=ribbon(scene,route);
const mesh=scene.children[0], geom=mesh.geometry;
assert(mesh.material.vertexColors && mesh.material.transparent && !mesh.material.depthWrite);
function read(frame,metres){
  path.show(frame);
  const n=1+geom.drawRange.count/6;
  assert.equal((n-1)*.25,metres);
  assert.equal(mesh.visible,metres>0);
  const p=geom.getAttribute('position'), c=geom.getAttribute('color');
  for(let i=0;i<n;i++){
    const a=new T.Vector3().fromBufferAttribute(p,2*i);
    const b=new T.Vector3().fromBufferAttribute(p,2*i+1);
    assert(Math.abs(a.distanceTo(b)-1.65)<1e-5);
    assert.equal(c.getW(2*i),c.getW(2*i+1));
    if(i>0)assert(c.getW(2*i)<=c.getW(2*i-2));
    if((n-1-i)*.25>=6)assert.equal(c.getW(2*i),1);
    if((n-1-i)*.25===3)assert.equal(c.getW(2*i),.5);
  }
  assert.equal(c.getW(2*n-1),0);
  return [p.array.slice(0,6*n),c.array.slice(0,8*n)];
}
const start=read(0,23);
assert.deepEqual(read(1,23),start);
read(3,16);
read(4,5);
read(5,0);
read(6,10);
read(7,0);
assert.deepEqual(read(0,23),start);
assert.equal(path.toggle(),false);
path.show(1);
assert(!mesh.visible);
assert.equal(path.toggle(),true);
assert.deepEqual(read(2,23),start);
"""
    subprocess.run(["node", "--input-type=module"], input=check, text=True, cwd=tmp_path, check=True, timeout=30)
