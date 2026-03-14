#!/usr/bin/env python3
"""
Camera calibration script using a checkerboard pattern with web viewer.
Optimized for low-resource systems like Raspberry Pi.
"""

import cv2
import numpy as np
import os
import yaml
import threading
import time
import signal
import json
import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

BOARD_W      = 9
BOARD_H      = 7
SQUARE_SIZE  = 20.0
MIN_CAPTURES = 90
ZONES_X      = 5
ZONES_Y      = 5
INTERVAL     = 1.0

curpath   = os.path.realpath(__file__)
this_path = os.path.dirname(curpath)
out_path  = os.path.join(this_path, 'camera_calib.npz')
frames_dir = os.path.join(this_path, 'calib_frames')
raw_frames_dir = os.path.join(this_path, 'calib_frames_raw')

with open(os.path.join(this_path, 'config.yaml'), 'r') as yf:
    cfg = yaml.safe_load(yf)

FRAME_W = cfg['video']['default_res_w']
FRAME_H = cfg['video']['default_res_h']

objp = np.zeros((BOARD_H * BOARD_W, 3), np.float32)
objp[:, :2] = np.mgrid[0:BOARD_W, 0:BOARD_H].T.reshape(-1, 2)
objp *= SQUARE_SIZE

obj_points = []
img_points = []
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


class CalibState:
    def __init__(self):
        self.lock = threading.Lock()
        self.current_frame = None
        self.captured = 0
        self.total_captures = MIN_CAPTURES
        self.zones_covered = set()
        self.zone_counts = {}
        self.current_zone = None
        self.current_tilt = 0.0
        self.board_found = False

state = CalibState()


def is_valid_corners(corners, min_spread=0.2):
    """
    Validate that detected corners are geometrically sound.
    Returns True if corners are not clustered.
    """
    if corners is None or len(corners) != BOARD_W * BOARD_H:
        return False
    
    pts = corners.reshape(-1, 2)
    
    # Check bounding box is large enough (not clustered)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    width = x_max - x_min
    height = y_max - y_min
    
    # Corners should span at least 8% of frame in each dimension
    if width < FRAME_W * min_spread or height < FRAME_H * min_spread:
        return False
    
    # Check for collinearity: corners should have decent spread in both x and y
    x_std = np.std(pts[:, 0])
    y_std = np.std(pts[:, 1])
    
    if x_std < 5 or y_std < 5:
        return False
    
    return True


def open_camera():
    import subprocess
    try:
        lsusb = subprocess.check_output(['lsusb']).decode()
        if 'Camera' in lsusb:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            return cap, 'usb'
    except:
        pass
    
    try:
        from picamera2 import Picamera2
        picam2 = Picamera2()
        picam2.configure(picam2.create_video_configuration(
            main={"format": "XRGB8888", "size": (FRAME_W, FRAME_H)}))
        picam2.start()
        return picam2, 'csi'
    except Exception as e:
        raise RuntimeError(f"No camera available: {e}")


def read_frame(cam, cam_type):
    if cam_type == 'usb':
        ok, frame = cam.read()
        return frame if ok else None
    else:
        frame = cam.capture_array()
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame


def get_zone(corners):
    centroid = corners.mean(axis=0)[0]
    col = int((centroid[0] / FRAME_W) * ZONES_X)
    row = int((centroid[1] / FRAME_H) * ZONES_Y)
    col = max(0, min(ZONES_X - 1, col))
    row = max(0, min(ZONES_Y - 1, row))
    return (col, row)


def estimate_tilt(corners):
    pts = corners.reshape(-1, 2)
    bounds = [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    aspect = height / (width + 1e-6)
    tilt = min(1.0, abs(aspect - 1.0) / 1.0)
    return tilt


def draw_zone_grid(frame, zones_covered, current_zone=None):
    vis = frame.copy()
    cell_w = FRAME_W / ZONES_X
    cell_h = FRAME_H / ZONES_Y
    
    for row in range(ZONES_Y + 1):
        y = int(row * cell_h)
        cv2.line(vis, (0, y), (FRAME_W, y), (100, 100, 100), 1)
    for col in range(ZONES_X + 1):
        x = int(col * cell_w)
        cv2.line(vis, (x, 0), (x, FRAME_H), (100, 100, 100), 1)
    
    for col, row in zones_covered:
        x, y = int(col * cell_w), int(row * cell_h)
        cv2.rectangle(vis, (x + 2, y + 2), (x + int(cell_w) - 2, y + int(cell_h) - 2),
                     (0, 255, 0), -1)
    
    if current_zone:
        col, row = current_zone
        x, y = int(col * cell_w), int(row * cell_h)
        cv2.rectangle(vis, (x + 1, y + 1), (x + int(cell_w) - 1, y + int(cell_h) - 1),
                     (0, 255, 255), 2)
    
    return vis


class CalibHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return
    
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == '/':
            self.serve_html()
        elif path == '/mjpeg':
            self.serve_mjpeg()
        elif path == '/status':
            self.serve_status()
        elif path == '/thumb':
            frame_num = parse_qs(parsed.query).get('frame', [''])[0]
            self.serve_thumbnail(frame_num)
        else:
            self.send_error(404)
    
    def serve_html(self):
        html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Camera Calibration</title><style>
body{font-family:sans-serif;background:#1a1a1a;color:#fff;margin:0;padding:20px}
.container{max-width:1200px;margin:0 auto}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.card{background:#2a2a2a;border:1px solid #444;border-radius:8px;padding:15px}
.status{font-size:18px;padding:10px;margin:10px 0;border-radius:5px}
.good{background:#1a3a1a;color:#4ade80}.bad{background:#3a1a1a;color:#f87171} 
.stat{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #444}
.stat-label{font-weight:bold}.stat-value{color:#4a9eff}
.progress-bar{background:#444;height:20px;border-radius:4px;overflow:hidden;margin:10px 0}
.progress-fill{background:#4ade80;height:100%;transition:width 0.3s;display:flex;align-items:center;justify-content:center;color:#000;font-size:12px}
img{width:100%;border-radius:5px;background:#000}#live{max-height:500px;object-fit:contain}
.zone-map{font-family:monospace;background:#1a1a1a;padding:10px;border-radius:5px;border:1px solid #444;white-space:pre}
.thumbnails{display:grid;grid-template-columns:repeat(auto-fill, minmax(80px, 1fr));gap:8px;margin-top:10px}
.thumb{width:100%;aspect-ratio:4/3;background:#444;border-radius:4px;overflow:hidden}
.thumb img{width:100%;height:100%;object-fit:cover}
</style></head><body><div class="container"><h1>📷 Camera Calibration</h1>
<div class="grid"><div class="card"><h2>Live Stream</h2><img id="live" src="/mjpeg" alt="MJPEG"></div>
<div class="card"><h2>Status</h2><div id="board-status" class="status bad">🔴 No Board</div><div id="stats"></div></div></div>
<div class="card"><h2>Zone Coverage</h2><div class="zone-map" id="zone-map">Loading...</div></div>
<div class="card"><h2>Frames</h2><div class="thumbnails" id="thumbs"></div></div></div>
<script>
async function updateStatus(){try{const resp=await fetch('/status?t='+Date.now());const data=await resp.json();
const bd=document.getElementById('board-status');if(data.board_found){bd.innerHTML='🟢 Board Found';bd.className='status good'}
else{bd.innerHTML='🔴 No Board';bd.className='status bad'}
const pct=Math.round((data.captured/data.total)*100);const sd=document.getElementById('stats');
sd.innerHTML=`<div class="stat"><span class="stat-label">Captures:</span><span class="stat-value">${data.captured}/${data.total}</span></div>
<div class="progress-bar"><div class="progress-fill" style="width:${pct}%">${pct}%</div></div>
<div class="stat"><span class="stat-label">Zones:</span><span class="stat-value">${data.zones_covered}/${data.zones_total}</span></div>
<div class="stat"><span class="stat-label">Zone:</span><span class="stat-value">${data.current_zone||'-'}</span></div>
<div class="stat"><span class="stat-label">Tilt:</span><span class="stat-value">${data.tilt.toFixed(2)}</span></div>`;
document.getElementById('zone-map').textContent=data.zone_map;
const td=document.getElementById('thumbs');td.innerHTML=data.thumbnails.map((f,i)=>`<div class="thumb"><img src="/thumb?frame=${i}"></div>`).join('')}catch(e){}}
updateStatus();setInterval(updateStatus,500)
</script></body></html>"""
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())
    
    def serve_mjpeg(self):
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        
        frame_skip = 0
        while True:
            try:
                with state.lock:
                    frame = state.current_frame
                    board_found = state.board_found
                
                if frame is not None:
                    vis = frame.copy()
                    if frame_skip % 3 == 0:
                        vis = draw_zone_grid(vis, state.zones_covered, state.current_zone)
                    frame_skip += 1
                    
                    status_text = '✓ Board Found' if board_found else '✗ No Board'
                    color = (0, 255, 0) if board_found else (0, 0, 255)
                    cv2.putText(vis, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    ret, buf = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 30])
                    if ret:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n')
                        self.wfile.write(buf.tobytes())
                        self.wfile.write(b'\r\n')
                
                time.sleep(0.066)
            except:
                break
    
    def serve_status(self):
        try:
            with state.lock:
                captured = state.captured
                zones_covered = len(state.zones_covered)
                zones_total = ZONES_X * ZONES_Y
                current_zone = state.current_zone
                tilt = state.current_tilt
                board_found = state.board_found
                zone_counts = state.zone_counts.copy()
            
            zone_lines = []
            for row in range(ZONES_Y):
                rowstr = ""
                for col in range(ZONES_X):
                    z = (col, row)
                    n = zone_counts.get(z, 0)
                    if n > 0:
                        rowstr += f"{n:2d} "
                    else:
                        rowstr += " .  "
                zone_lines.append(rowstr)
            zone_map = '\n'.join(zone_lines)
            
            try:
                thumbs = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
            except:
                thumbs = []
            
            zone_name = {
                (0,0):'TL',(1,0):'T1',(2,0):'TC',(3,0):'T2',(4,0):'TR',
                (0,1):'L1',(1,1):'M1',(2,1):'M2',(3,1):'M3',(4,1):'R1',
                (0,2):'ML',(1,2):'M4',(2,2):'MC',(3,2):'M5',(4,2):'MR',
                (0,3):'L2',(1,3):'M6',(2,3):'M7',(3,3):'M8',(4,3):'R2',
                (0,4):'BL',(1,4):'B1',(2,4):'BC',(3,4):'B2',(4,4):'BR',
            }
            zone_label = zone_name.get(current_zone, str(current_zone)) if current_zone else None
            
            data = {
                'captured': captured, 'total': state.total_captures,
                'zones_covered': zones_covered, 'zones_total': zones_total,
                'current_zone': zone_label, 'tilt': tilt, 'board_found': board_found,
                'zone_map': zone_map, 'thumbnails': thumbs
            }
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        except Exception as e:
            self.send_error(500, str(e))
    
    def serve_thumbnail(self, frame_name):
        try:
            if frame_name.isdigit():
                frame_name = f'frame_{int(frame_name):03d}.jpg'
            filepath = os.path.join(frames_dir, frame_name)
            if not os.path.exists(filepath):
                self.send_error(404)
                return
            with open(filepath, 'rb') as f:
                data = f.read()
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', len(data))
            self.end_headers()
            self.wfile.write(data)
        except:
            self.send_error(500)


def run_calibration():
    """Run fisheye calibration with multiple strategies"""
    global obj_points, img_points
    
    if len(obj_points) < 15:
        print(f"✗ Not enough frames ({len(obj_points)} < 15)")
        return False
    
    print(f"Calibrating with {len(obj_points)} frames...")
    
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    
    # Try different strategies to find a subset that calibrates
    strategies = [
        ("all frames", list(range(len(obj_points)))),
        ("every 2nd frame", list(range(0, len(obj_points), 2))),
        ("every 3rd frame", list(range(0, len(obj_points), 3))),
        ("first 100", list(range(min(100, len(obj_points))))),
        ("last 100", list(range(max(0, len(obj_points)-100), len(obj_points)))),
        ("middle 80", list(range(max(0, len(obj_points)//2-40), min(len(obj_points), len(obj_points)//2+40)))),
        ("random 80", np.random.choice(len(obj_points), min(80, len(obj_points)), replace=False).tolist()),
    ]
    
    for strategy_name, indices in strategies:
        if len(indices) < 15:
            continue
        
        try:
            K = np.array([[FRAME_W, 0, FRAME_W/2],
                          [0, FRAME_W, FRAME_H/2],
                          [0, 0, 1]], dtype=np.float32)
            D = np.zeros(4)
            
            obj_pts_subset = [obj_points[i] for i in indices]
            img_pts_subset = [img_points[i] for i in indices]
            
            rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
                obj_pts_subset, img_pts_subset, (FRAME_W, FRAME_H), K, D, None, None, flags)
            
            print(f"✓ Calibration succeeded with {len(indices)} frames ({strategy_name})")
            print(f"RMS Error: {rms:.4f} px")
            
            # Per-frame stats
            errors = []
            for i, (op, ip) in enumerate(zip(obj_pts_subset, img_pts_subset)):
                try:
                    img_p, _ = cv2.fisheye.projectPoints(op, rvecs[i], tvecs[i], K, D)
                    err = cv2.norm(img_p, ip, cv2.NORM_L2) / len(ip)
                    errors.append(err)
                except:
                    pass
            
            if errors:
                print(f"Per-frame RMS: min={min(errors):.4f}, max={max(errors):.4f}, mean={np.mean(errors):.4f}")
            
            # Save calibration
            np.savez(out_path, camera_matrix=K, dist_coeffs=D, fisheye=True)
            print(f"✓ Calibration saved : {out_path}")
            return True
            
        except cv2.error as e:
            error_msg = str(e)[:100]
            print(f"⚠ Strategy '{strategy_name}' ({len(indices)} frames): {error_msg}")
            continue
    
    print(f"✗ All strategies failed to calibrate")
    return False


def recalibrate_from_saved():
    """Recalibrate from previously saved raw frames"""
    global obj_points, img_points
    
    print(f"Loading raw frames from {raw_frames_dir}...")
    if not os.path.exists(raw_frames_dir):
        print(f"✗ No such directory: {raw_frames_dir}")
        return
    
    frames = sorted([f for f in os.listdir(raw_frames_dir) if f.endswith('.jpg')])
    if not frames:
        print(f"✗ No frames found")
        return
    
    print(f"Found {len(frames)} frames. Detecting corners with validation...\n")
    obj_points.clear()
    img_points.clear()
    valid_count = 0
    
    for fname in frames:
        frame = cv2.imread(os.path.join(raw_frames_dir, fname))
        if frame is None:
            continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # gray_adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        #                             cv2.THRESH_BINARY, 11, 2)
        found, corners = cv2.findChessboardCorners(
            gray, (BOARD_W, BOARD_H),
            cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
        
        if found and is_valid_corners(corners):
            corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp.reshape(1, -1, 3))
            img_points.append(corners_sub.reshape(1, -1, 2))
            valid_count += 1
            print(f"  {fname} — ✓")
        else:
            print(f"  {fname} — ✗")
    
    print(f"\n✓ Validation complete: {valid_count}/{len(frames)} frames passed")
    if valid_count >= 15:
        run_calibration()
    else:
        print(f"✗ Need at least 15 valid frames")


def calibration_loop(cam, cam_type, args):
    global obj_points, img_points
    last_capture_time = time.time()
    all_zones = set((c, r) for c in range(ZONES_X) for r in range(ZONES_Y))
    
    interrupted = [False]
    def on_sigint(sig, frame_):
        interrupted[0] = True
        print("\nInterrupted — calibrating on current frames...")
    signal.signal(signal.SIGINT, on_sigint)
    
    print("Calibration loop started. Ctrl+C to stop.\n")
    
    frame_count = 0
    while not interrupted[0]:
        frame = read_frame(cam, cam_type)
        if frame is None:
            time.sleep(0.05)
            continue
        
        with state.lock:
            state.current_frame = frame.copy()
        
        found = False
        corners = None
        frame_count += 1
        
        if frame_count % 3 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray, (BOARD_W, BOARD_H), cv2.CALIB_CB_FAST_CHECK)
        
        with state.lock:
            state.board_found = found
        
        now = time.time()
        if found and corners is not None and is_valid_corners(corners):
            zone = get_zone(corners)
            tilt = estimate_tilt(corners)
            
            with state.lock:
                state.current_zone = zone
                state.current_tilt = tilt
            
            if now - last_capture_time >= args.interval:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                obj_points.append(objp.reshape(1, -1, 3))
                img_points.append(corners_sub.reshape(1, -1, 2))
                last_capture_time = now
                
                with state.lock:
                    state.captured += 1
                    state.zones_covered.add(zone)
                    state.zone_counts[zone] = state.zone_counts.get(zone, 0) + 1
                
                # Save raw frame
                cv2.imwrite(os.path.join(raw_frames_dir, f'frame_{state.captured:03d}.jpg'), frame)
                
                # Save detected frame
                preview = frame.copy()
                cv2.drawChessboardCorners(preview, (BOARD_W, BOARD_H), corners_sub, True)
                cv2.imwrite(os.path.join(frames_dir, f'frame_{state.captured:03d}.jpg'), preview)
                
                print(f"  [{state.captured}/{args.captures}] Zone={zone} Tilt={tilt:.2f}")
                
                done = (state.captured >= args.captures and state.zones_covered == all_zones)
                if done:
                    print("\n✓ All zones complete!")
                    break
        
        time.sleep(0.05)
    
    if cam_type == 'usb':
        cam.release()
    else:
        cam.stop()
    
    if len(obj_points) >= 15:
        run_calibration()


def main():
    parser = argparse.ArgumentParser(description='Fisheye camera calibration')
    parser.add_argument('--interval', type=float, default=INTERVAL)
    parser.add_argument('--captures', type=int, default=MIN_CAPTURES)
    parser.add_argument('--balance', type=float, default=0.0)
    parser.add_argument('--port', type=int, default=9999)
    parser.add_argument('--recalibrate', action='store_true', 
                       help='Recalibrate from saved raw frames without capturing')
    args = parser.parse_args()
    
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(raw_frames_dir, exist_ok=True)
    state.total_captures = args.captures
    
    if args.recalibrate:
        print("Recalibration mode — skipping capture\n")
        recalibrate_from_saved()
        return
    
    cam, cam_type = open_camera()
    print(f"Camera: {cam_type} @ {FRAME_W}x{FRAME_H}")
    print(f"Checkerboard: {BOARD_W}x{BOARD_H}, {SQUARE_SIZE}mm")
    print(f"Target: {args.captures} captures ({ZONES_X*ZONES_Y} zones)")
    print(f"\n🌐 Open: http://<ip>:{args.port}")
    print(f"Ctrl+C to stop\n")
    print(f"Tip: Recalibrate with: python3 calibrate_camera.py --recalibrate\n")
    
    try:
        server = HTTPServer(('0.0.0.0', args.port), CalibHandler)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        print(f"✓ Web server on port {args.port}\n")
    except Exception as e:
        print(f"⚠ Server failed: {e}")
    
    try:
        calibration_loop(cam, cam_type, args)
    except KeyboardInterrupt:
        print("Shutdown...")
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
