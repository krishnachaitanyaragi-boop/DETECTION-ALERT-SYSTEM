from flask import Flask, jsonify, render_template
import os
from datetime import datetime
from ultralytics import YOLO
import threading
import cv2
import time
import requests

# Ensure Flask can find templates in the current folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=BASE_DIR, static_folder=os.path.join(BASE_DIR, "static"))
alert_status = {"motion_detected": False, "last_motion_time": None, "detections": []}
model = None

# ---- TWILIO CONFIG ----
TWILIO_ACCOUNT_SID = "AC4647aec0e8b02f7e35248f5090fa7f53"
TWILIO_AUTH_TOKEN = "3f16ca20a0cbe642a6543973cf1e0600"
TWILIO_WHATSAPP_NUMBER = "+15342009029"
YOUR_PHONE_NUMBER = "+917989266890"

def send_alert():
    url = f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_ACCOUNT_SID}/Messages.json"
    data = {
        "From": TWILIO_WHATSAPP_NUMBER,
        "To": YOUR_PHONE_NUMBER,
        "Body": "🚨 AgriGuard Alert: Motion detected on your farm!"
    }
    print("[INFO] Sending WhatsApp alert...")
    response = requests.post(url, data=data, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN))
    print("Alert sent!" if response.status_code == 201 else f"Error: {response.text}")

def motion_detection():
    global alert_status
    global model
    # Load YOLO model once
    if model is None:
        model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0)
    time.sleep(2)
    first_frame = None
    print("🚜 Motion detection started (Press CTRL+C to stop)")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if first_frame is None:
            first_frame = gray
            continue

        frame_delta = cv2.absdiff(first_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion = False
        for contour in contours:
            if cv2.contourArea(contour) < 3000:
                continue
            motion = True
            (x, y, w, h) = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Run YOLO object detection
        detections_list = []
        try:
            results = model.predict(frame, imgsz=640, conf=0.35, verbose=False)
            if results and len(results) > 0:
                r = results[0]
                names = r.names if hasattr(r, 'names') and r.names else model.names
                for box in r.boxes:
                    cls_id = int(box.cls[0]) if box.cls is not None else -1
                    conf = float(box.conf[0]) if box.conf is not None else 0.0
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else (names[cls_id] if 0 <= cls_id < len(names) else str(cls_id))
                    detections_list.append({
                        "label": label,
                        "confidence": round(conf, 3),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
                    })
                    # draw bbox
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"{label} {int(conf*100)}%", (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        except Exception as e:
            print(f"[YOLO ERROR] {e}")

        # Determine alert state: if motion or any objects detected
        has_objects = len(detections_list) > 0
        if motion or has_objects:
            if not alert_status["motion_detected"]:
                alert_status["motion_detected"] = True
                alert_status["last_motion_time"] = datetime.now().isoformat()
                send_alert()
                first_frame = gray
        else:
            alert_status["motion_detected"] = False

        # Update detections in status
        alert_status["detections"] = detections_list

        cv2.imshow("Smart Fence Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

@app.route("/")
def home():
    return render_template("dashboard.html")

@app.route("/status")
def status():
    return jsonify(alert_status)

if __name__ == "__main__":
    # Run motion detection in background thread
    threading.Thread(target=motion_detection, daemon=True).start()
    app.run(debug=True, use_reloader=False)

