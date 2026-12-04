export function releaseCamera(stream, videoElement) {
  if (stream) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
  }
  if (videoElement) {
    videoElement.srcObject = null;
  }
}
