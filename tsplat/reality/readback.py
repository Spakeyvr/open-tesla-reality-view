"""Bounded local transfer from the WebGL framebuffer into the movie encoders."""

from __future__ import annotations

import secrets
from functools import partial
from threading import Lock

import numpy as np

from ..serve import RangeHandler, Server

# Chromium's automation channel is a poor fit for multi-megabyte strings.
# Use three GPU pixel buffers. Read each after rendering the next two views,
# then let Chromium transfer the binary Blob while we submit more draws.
# Two simultaneous requests can complete in either order. The receiver
# returns the frames in their original order, independent of delivery time.
_READ = """async ([first, keys]) => {
  const {render,canvas}=await window.world;
  const gl=canvas.getContext("webgl2"), w=canvas.width, h=canvas.height;
  const raw=new Uint8Array(4*w*h);
  const transfers=[null,null], buffers=[], failed=[];
  async function send(i) {
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER,buffers[i%3]);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER,0,raw);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);
    // Constructing the Blob snapshots the bytes before raw is reused.
    const body=new Blob([raw],{type:"application/octet-stream"});
    const slot=i%2;
    await check(slot);
    transfers[slot]=fetch(keys[i],{
      method:"POST",body,mode:"same-origin",credentials:"omit",redirect:"error"
    }).then(response=>[i,response.status],()=>[i,0]);
  }
  async function check(slot) {
    if(!transfers[slot]) return;
    const [index,status]=await transfers[slot];
    if(status!==204) failed.push([index,status]);
    transfers[slot]=null;
  }
  try {
    for(let i=0;i<3;i++) {
      const buf=gl.createBuffer();
      buffers.push(buf);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER,buf);
      gl.bufferData(gl.PIXEL_PACK_BUFFER,raw.length,gl.STREAM_READ);
    }
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);
    for(let i=0;i<keys.length;i++) {
      await render(first+i);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER,buffers[i%3]);
      gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,0);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);
      if(i>=2) await send(i-2);
    }
    for(let i=Math.max(0,keys.length-2);i<keys.length;i++) await send(i);
    for(let slot=0;slot<2;slot++) await check(slot);
    if(gl.isContextLost() || gl.getError()!==gl.NO_ERROR) throw Error("WebGL readback failed");
    return failed;
  } finally {
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);
    for(const buf of buffers) gl.deleteBuffer(buf);
  }
}"""


class Frames:
    """Only an active export accepts pixels. Each request consumes one private slot.

    There is no file upload, filename, HTTP endpoint or secret in a saved world.
    """

    def __init__(self, size):
        self.width, self.height = size
        self.length = self.width * self.height * 4
        # The next batch may overlap the previous one in the encoder.
        self.limit = min(12, (96 * 1024**2) // self.length)
        self.lock = Lock()
        self.slots = {}

    def server(self, folder):
        frames = self

        class Receiver(RangeHandler):
            # Reuse the two upload connections over a long recording.
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                host = f"127.0.0.1:{self.server.server_port}"
                if not (
                    self.headers.get("Host") == host
                    and self.headers.get("Origin") == f"http://{host}"
                    and self.headers.get("Content-Type") == "application/octet-stream"
                    and self.headers.get_all("Content-Length") == [str(frames.length)]
                    and "Transfer-Encoding" not in self.headers
                ):
                    self.send_error(403)
                    return
                with frames.lock:
                    dest = frames.slots.pop(self.path, None)
                if dest is None:
                    self.send_error(404)
                    return
                self.connection.settimeout(15)
                pixels = np.empty((frames.height, frames.width, 4), dtype=np.uint8)
                if self.rfile.readinto(pixels) != frames.length:
                    self.send_error(400)
                    return
                import cv2

                image = cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
                cv2.flip(image, 0, image)
                output, index = dest
                output[index] = image
                self.send_response(204)
                self.end_headers()

        return Server(("127.0.0.1", 0), partial(Receiver, directory=str(folder)))

    def read(self, page, first, count, recover=None):
        if not 0 < count <= self.limit:
            raise ValueError("invalid render batch length")
        frames = [None] * count
        keys = ["/" + secrets.token_hex(24) for _ in frames]
        with self.lock:
            self.slots = {key: (frames, i) for i, key in enumerate(keys)}
        try:
            failed = page.evaluate(_READ, [int(first), keys])
            # Drain all outstanding fetches before seeking. A connection can
            # fail after the server consumed its one-use key. Never reuse it
            # or send an incomplete batch to either movie encoder.
            for i, status in failed or ():
                if recover is None or not 0 <= i < count:
                    raise ValueError(f"render transfer failed (HTTP status {status})")
                if frames[i] is None:
                    print(f"Recovering frame {first + i + 1} after local transfer failure ({status})", flush=True)
                    frames[i] = recover(first + i)
            if any(frame is None for frame in frames):
                raise ValueError("incomplete render batch")
            return frames
        finally:
            with self.lock:
                self.slots.clear()
