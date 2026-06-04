# app.py
from flask import Flask, render_template, Response, jsonify, send_from_directory
from ultralytics import YOLO
import cv2
import sqlite3
import time
from datetime import datetime, timedelta
import os
import sys

from animal_data import animal_info

def create_database():
    conn = sqlite3.connect("animals.db")
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS detections(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        animal TEXT,
        confidence REAL,
        detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_animal ON detections(animal)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_detected_at ON detections(detected_at)")
    conn.commit()
    conn.close()

app = Flask(__name__)
create_database()

# ----------------------------
# LOAD MODEL WITH ERROR HANDLING
# ----------------------------
model = None
try:
    model = YOLO("best.pt")
    print("✅ Model loaded successfully")
    print(f"📋 Model classes: {model.names}")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# ----------------------------
# CAMERA INITIALIZATION
# ----------------------------
camera = None
camera_available = False

def init_camera():
    global camera, camera_available
    try:
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            print("⚠️ Could not open camera index 0. Trying index 1...")
            camera = cv2.VideoCapture(1)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera_available = True
            print("✅ Camera initialized successfully")
        else:
            print("❌ No camera found. Will use fallback test image mode.")
            camera_available = False
    except Exception as e:
        print(f"Camera error: {e}")
        camera_available = False

init_camera()

# ----------------------------
# GLOBAL STATE
# ----------------------------
latest_detection = {"animal": None, "confidence": 0, "timestamp": None}
last_saved_animal = None
last_save_time = 0
detection_count = 0

# ----------------------------
# DATABASE FUNCTIONS
# ----------------------------
def save_detection(animal, confidence):
    global detection_count
    conn = sqlite3.connect("animals.db")
    cur = conn.cursor()
    cur.execute("INSERT INTO detections(animal, confidence) VALUES (?,?)", (animal, confidence))
    conn.commit()
    conn.close()
    detection_count += 1

def get_detection_stats(hours=24):
    conn = sqlite3.connect("animals.db")
    cur = conn.cursor()
    since_time = (datetime.now() - timedelta(hours=hours)).isoformat()
    cur.execute("SELECT COUNT(*) FROM detections WHERE detected_at > ?", (since_time,))
    total = cur.fetchone()[0]
    cur.execute("""
        SELECT animal, COUNT(*) as count, AVG(confidence) as avg_conf
        FROM detections WHERE detected_at > ? GROUP BY animal ORDER BY count DESC
    """, (since_time,))
    by_animal = [{"animal": row[0], "count": row[1], "avg_confidence": round(row[2], 1)} for row in cur.fetchall()]
    cur.execute("""
        SELECT strftime('%H', detected_at) as hour, COUNT(*)
        FROM detections WHERE detected_at > datetime('now', '-12 hours')
        GROUP BY hour ORDER BY hour
    """)
    hourly = [{"hour": int(row[0]), "count": row[1]} for row in cur.fetchall()]
    conn.close()
    return {"total": total, "by_animal": by_animal, "hourly": hourly}

# ----------------------------
# VIDEO STREAM WITH DETECTION
# ----------------------------
def generate_frames():
    global latest_detection, last_saved_animal, last_save_time, camera_available, camera
    
    if not camera_available or camera is None:
        # Fallback: generate a test pattern with text
        print("⚠️ Running in fallback mode - no camera")
        while True:
            frame = 255 * np.ones((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera not available", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.putText(frame, "Check camera connection", (50, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 1)
            ret, buffer = cv2.imencode(".jpg", frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.05)
        return

    while True:
        success, frame = camera.read()
        if not success:
            print("⚠️ Failed to read frame from camera")
            time.sleep(0.1)
            continue
        
        # Run detection
        try:
            results = model.predict(source=frame, conf=0.25, verbose=False)
        except Exception as e:
            print(f"Model inference error: {e}")
            results = []
        
        detected_in_frame = False
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                conf = float(box.conf[0])
                if conf < 0.25:
                    continue
                cls = int(box.cls[0])
                animal = model.names[cls].title()
                detected_in_frame = True
                
                # Update global state
                latest_detection = {
                    "animal": animal,
                    "confidence": round(conf * 100, 2),
                    "timestamp": datetime.now().isoformat()
                }
                print(f"🦁 DETECTED: {animal} with {conf*100:.1f}% confidence")
                
                # Save to DB with rate limiting
                current_time = time.time()
                if animal != last_saved_animal or current_time - last_save_time > 10:
                    save_detection(animal, round(conf * 100, 2))
                    last_saved_animal = animal
                    last_save_time = current_time
                
                # Draw bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)
                cv2.rectangle(frame, (x1, y1-30), (x2, y1), (0, 255, 100), -1)
                label = f"{animal} {conf:.0%}"
                cv2.putText(frame, label, (x1+5, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                
                # Confidence bar
                bar_width = int((x2 - x1) * conf)
                cv2.rectangle(frame, (x1, y2+2), (x1+bar_width, y2+8), (0, 255, 100), -1)
        
        # If nothing detected, optionally show a message
        if not detected_in_frame and latest_detection.get("animal"):
            # Keep last detection but don't clear
            pass
        
        # Encode frame
        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ----------------------------
# ROUTES
# ----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/current")
def current_detection():
    animal = latest_detection.get("animal")
    if not animal:
        return jsonify({"detected": False})
    info = animal_info.get(animal, {})
    return jsonify({
        "detected": True,
        "name": animal,
        "confidence": latest_detection["confidence"],
        "timestamp": latest_detection["timestamp"],
        "scientific_name": info.get("scientific_name", "Unknown"),
        "habitat": info.get("habitat", "Unknown"),
        "diet": info.get("diet", "Unknown"),
        "conservation": info.get("conservation", "Unknown"),
        "speed": info.get("speed", "Unknown"),
        "fact": info.get("fact", "No fact available"),
        "sound": info.get("sound", None)
    })

@app.route("/api/history")
def detection_history():
    conn = sqlite3.connect("animals.db")
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT id, animal, confidence, detected_at FROM detections ORDER BY detected_at DESC LIMIT 30")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return jsonify(rows)

@app.route("/api/stats")
def detection_stats():
    stats = get_detection_stats(24)
    return jsonify(stats)

@app.route("/api/sounds/<path:filename>")
def serve_sound(filename):
    return send_from_directory("static/sounds", filename)

@app.route("/api/status")
def status():
    """Health check endpoint"""
    return jsonify({
        "camera_available": camera_available,
        "model_loaded": model is not None,
        "last_detection": latest_detection.get("animal")
    })

# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    os.makedirs("static/sounds", exist_ok=True)
    import numpy as np  # for fallback
    app.run(host="0.0.0.0", port=5000, debug=True)