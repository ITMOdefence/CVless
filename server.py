import argparse
import io
import struct
from pathlib import Path
from uuid import uuid4

import uvicorn
from anyio import Lock, WouldBlock, fail_after
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool


MAX_JPEG_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
UPLOAD_TIMEOUT_S = 5
FRAME_ID = struct.Struct("!Q")
MAX_WS_MESSAGE_BYTES = FRAME_ID.size + MAX_JPEG_BYTES


def decode_jpeg(payload):
    try:
        with Image.open(io.BytesIO(payload), formats=("JPEG",)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "JPEG exceeds the pixel limit")
            return image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "JPEG exceeds the pixel limit") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Invalid JPEG") from exc


def create_app(estimate):
    app = FastAPI(title="CVless")
    inference = Lock()

    def acquire_inference():
        try:
            inference.acquire_nowait()
        except WouldBlock as exc:
            raise HTTPException(503, "Server is processing another frame") from exc

    async def estimate_frame(frame_id, jpeg):
        persons = await run_in_threadpool(lambda: estimate(decode_jpeg(jpeg)))
        return {"frame_id": frame_id, "persons": persons}

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/detect")
    async def detect(request: Request):
        content_type = request.headers.get("content-type", "").partition(";")[0]
        if content_type.strip().lower() != "image/jpeg":
            raise HTTPException(415, "Expected image/jpeg")
        frame_id = request.headers.get("x-frame-id")
        if frame_id is None:
            frame_id = uuid4().hex
        if not frame_id or len(frame_id) > 128:
            raise HTTPException(400, "Expected X-Frame-Id (1-128 characters)")
        length = request.headers.get("content-length")
        if length is not None:
            try:
                byte_count = int(length)
            except ValueError as exc:
                raise HTTPException(400, "Invalid Content-Length") from exc
            if byte_count > MAX_JPEG_BYTES:
                raise HTTPException(413, "JPEG exceeds the byte limit")
        acquire_inference()
        try:
            payload = bytearray()
            with fail_after(UPLOAD_TIMEOUT_S):
                async for chunk in request.stream():
                    if len(payload) + len(chunk) > MAX_JPEG_BYTES:
                        raise HTTPException(413, "JPEG exceeds the byte limit")
                    payload.extend(chunk)
            return await estimate_frame(frame_id, payload)
        except TimeoutError as exc:
            raise HTTPException(408, "JPEG upload timed out") from exc
        finally:
            inference.release()

    @app.websocket("/v1/detect/ws")
    async def detect_stream(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                packet = message.get("bytes")
                if packet is None:
                    await websocket.close(code=1003, reason="Expected a binary message")
                    return
                if len(packet) > MAX_WS_MESSAGE_BYTES:
                    await websocket.close(code=1009, reason="JPEG exceeds the byte limit")
                    return

                frame_id = None
                try:
                    if len(packet) < FRAME_ID.size:
                        raise HTTPException(400, "Expected an 8-byte frame ID followed by JPEG")
                    frame_id = str(FRAME_ID.unpack_from(packet)[0])
                    acquire_inference()
                    try:
                        result = await estimate_frame(frame_id, memoryview(packet)[FRAME_ID.size:])
                    finally:
                        inference.release()
                except HTTPException as exc:
                    result = {"frame_id": frame_id,
                              "error": {"status": exc.status_code, "detail": exc.detail}}
                await websocket.send_json(result)
        except WebSocketDisconnect:
            return

    return app


def main():
    parser = argparse.ArgumentParser(description="CVless HTTP and WebSocket server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--pose-model", type=Path,
                        default=Path(__file__).with_name("models") / "pose_landmarker_lite.task")
    parser.add_argument("--depth-model", choices=("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"),
                        default="depthpro2-s")
    parser.add_argument("--camera", type=Path, help="JSON with calibrated camera intrinsics")
    parser.add_argument("--pitch-deg", type=float, default=0, help="Camera tilt, positive down")
    parser.add_argument("--roll-deg", type=float, default=0, help="Clockwise tilt when looking forward")
    parser.add_argument("--max-persons", type=int, default=5)
    args = parser.parse_args()
    if not args.pose_model.is_file():
        parser.error(f"Pose model not found: {args.pose_model}. See README.md.")
    if args.max_persons < 1:
        parser.error("--max-persons must be positive")

    from vision import Camera, Estimator

    try:
        camera = Camera(args.camera, args.pitch_deg, args.roll_deg)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"Invalid camera configuration: {exc}")
    with Estimator(args.pose_model, args.depth_model, camera, args.max_persons) as estimate:
        uvicorn.run(
            create_app(estimate), host=args.host, port=args.port, http="h11", ws="websockets-sansio",
            ws_max_size=MAX_WS_MESSAGE_BYTES, ws_per_message_deflate=False,
        )


if __name__ == "__main__":
    main()
