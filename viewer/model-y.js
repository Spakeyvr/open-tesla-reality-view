// The recorded trajectory owns the vehicle transform. The controller owns
// the moving parts. Each call sets an absolute pose, including on seeks.
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {createModelY} from "./models/ModelYController.js";

export function sampleInputs(row, fps) {
  const signal = row[11] ? (row[12] ? "hazard" : "left") : (row[12] ? "right" : "off");
  return {
    distance: row[19] ?? row[7],
    speed: row[8],
    steer: row[9] / 360,
    brake: row[10] ? 1 : 0,
    signal,
    signalSince: (row[20] ?? 0) / fps,
    blink: row[21] === undefined || !!row[21],
    reverse: row[22] === undefined || row[22] < 0 ? null : !!row[22],
  };
}

export async function loadModelY(rig, base) {
  const {scene} = await new GLTFLoader().loadAsync(new URL("models/ModelY.glb", base).href);
  const car = createModelY(scene, {plate: false});
  // Input +Z is forward with +X to the driver's left. Local chase forward
  // is -Z. Match the rig's measured rear axle, 1.4 m behind its origin.
  scene.rotation.y = Math.PI;
  scene.position.z = 1.4 + car.root.userData.rearAxleZ;
  rig.add(scene);
  return (row, frame, fps) => car.sample(frame / fps, sampleInputs(row, fps));
}
