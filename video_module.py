import cv2
import numpy as np
import torch
from datetime import datetime, timedelta
import sqlite3
import json
import os
import time
import threading
from collections import deque, defaultdict

class WorkerTracker:
    """Track individual workers across video frames"""
    def __init__(self, worker_id, initial_bbox, has_hardhat, has_vest):
        self.worker_id = worker_id
        self.current_bbox = initial_bbox
        self.has_hardhat = has_hardhat
        self.has_vest = has_vest
        self.last_seen = datetime.now()
        self.appearance_count = 1
        self.violation_history = []
        self.ppe_removal_alert_sent = False
        self.ppe_removal_time = None
        
    def update(self, bbox, has_hardhat, has_vest):
        self.current_bbox = bbox
        self.previous_hardhat = self.has_hardhat
        self.previous_vest = self.has_vest
        self.has_hardhat = has_hardhat
        self.has_vest = has_vest
        self.last_seen = datetime.now()
        self.appearance_count += 1
        
        alerts = []
        if self.previous_hardhat and not self.has_hardhat:
            alerts.append("HARDHAT_REMOVED")
            self.violation_history.append((datetime.now(), "HARDHAT_REMOVED"))
            self.ppe_removal_alert_sent = False
        if self.previous_vest and not self.has_vest:
            alerts.append("VEST_REMOVED")
            self.violation_history.append((datetime.now(), "VEST_REMOVED"))
            self.ppe_removal_alert_sent = False
            
        return alerts
    
    def is_active(self, max_age_seconds=5):
        return (datetime.now() - self.last_seen).seconds < max_age_seconds
    
    def get_status(self):
        return {
            "id": self.worker_id,
            "has_hardhat": self.has_hardhat,
            "has_vest": self.has_vest,
            "safe": self.has_hardhat and self.has_vest,
            "last_seen": self.last_seen.isoformat(),
            "violation_count": len(self.violation_history)
        }

class AlertSystem:
    """Handle real-time alerts for PPE violations"""
    def __init__(self, enable_sound=True, enable_sms=False, sms_phone=None):
        self.enable_sound = enable_sound
        self.enable_sms = enable_sms
        self.sms_phone = sms_phone
        self.alert_log = []
        self.alert_cooldown = {}
        self.cooldown_seconds = 30
        
    def send_alert(self, alert_type, worker_id=None, location="Underground"):
        current_time = datetime.now()
        
        last_alert = self.alert_cooldown.get(alert_type)
        if last_alert and (current_time - last_alert).seconds < self.cooldown_seconds:
            return
        
        self.alert_cooldown[alert_type] = current_time
        
        message = f"SAFETY ALERT: {alert_type}"
        if worker_id:
            message += f" - Worker #{worker_id}"
        message += f" at {location} - {current_time.strftime('%H:%M:%S')}"
        
        self.alert_log.append({
            "timestamp": current_time.isoformat(),
            "type": alert_type,
            "worker_id": worker_id,
            "message": message
        })
        
        print(f"\n[ALERT] {message}\n")
        
        if self.enable_sound:
            self._play_alert_sound()
        
        if self.enable_sms and self.sms_phone:
            self._send_sms_alert(message)
        
        return message
    
    def _play_alert_sound(self):
        try:
            import sys
            if sys.platform == "win32":
                import winsound
                winsound.Beep(1000, 500)
            else:
                print('\a')
        except:
            pass
    
    def _send_sms_alert(self, message):
        print(f"[SMS] Would send: {message} to {self.sms_phone}")
    
    def get_recent_alerts(self, last_minutes=10):
        cutoff = datetime.now() - timedelta(minutes=last_minutes)
        return [a for a in self.alert_log if datetime.fromisoformat(a['timestamp']) > cutoff]

class MiningVideoAnalyzer:
    def __init__(self, enable_alerts=True, sms_phone=None):
        print("Loading YOLO model...")
        self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        self.model.conf = 0.5
        self.model.iou = 0.45
        
        self.workers = {}
        self.next_worker_id = 0
        self.tracking_history = deque(maxlen=5000)
        
        self.total_frames_processed = 0
        self.violation_count = 0
        
        self.is_underground = True
        self.low_light_mode = False
        self.alert_system = AlertSystem(
            enable_sound=enable_alerts,
            enable_sms=(sms_phone is not None),
            sms_phone=sms_phone
        ) if enable_alerts else None
        
        self.active_violations = {}
        self.resolved_violations = []
        
        self.init_database()
        
    def init_database(self):
        conn = sqlite3.connect('mineguard.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS ppe_violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                worker_id TEXT,
                violation_type TEXT,
                start_time TEXT,
                end_time TEXT,
                duration_seconds REAL,
                location TEXT,
                snapshot_path TEXT,
                resolved BOOLEAN DEFAULT 0
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS alerts_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_time TEXT,
                alert_type TEXT,
                worker_id TEXT,
                message TEXT,
                acknowledged BOOLEAN DEFAULT 0
            )
        ''')
        
        conn.commit()
        conn.close()
        print("Database initialized for PPE tracking")
    
    def detect_ppe_on_person(self, frame, bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        
        head_y1 = y1
        head_y2 = y1 + int((y2 - y1) * 0.2)
        head_roi = frame[head_y1:head_y2, x1:x2]
        
        torso_y1 = y1 + int((y2 - y1) * 0.2)
        torso_y2 = y1 + int((y2 - y1) * 0.7)
        torso_roi = frame[torso_y1:torso_y2, x1:x2]
        
        has_hardhat = False
        has_vest = False
        
        if head_roi.size > 0:
            if self.low_light_mode:
                head_hsv = cv2.cvtColor(head_roi, cv2.COLOR_BGR2HSV)
                hardhat_colors = [
                    ([5, 50, 50], [15, 255, 255]),
                    ([20, 50, 50], [30, 255, 255]),
                    ([0, 0, 200], [180, 30, 255]),
                    ([100, 50, 50], [130, 255, 255])
                ]
                for lower, upper in hardhat_colors:
                    mask = cv2.inRange(head_hsv, np.array(lower), np.array(upper))
                    if cv2.countNonZero(mask) > head_roi.shape[0] * head_roi.shape[1] * 0.3:
                        has_hardhat = True
                        break
            else:
                avg_color = np.mean(head_roi, axis=(0, 1))
                if (avg_color[0] > 100 and avg_color[1] > 50 and avg_color[2] < 150) or \
                   (avg_color[0] < 80 and avg_color[1] > 100 and avg_color[2] > 100) or \
                   (avg_color[0] > 200 and avg_color[1] > 200 and avg_color[2] > 200):
                    has_hardhat = True
        
        if torso_roi.size > 0:
            torso_hsv = cv2.cvtColor(torso_roi, cv2.COLOR_BGR2HSV)
            highvis_lower = np.array([20, 100, 100])
            highvis_upper = np.array([30, 255, 255])
            mask = cv2.inRange(torso_hsv, highvis_lower, highvis_upper)
            if cv2.countNonZero(mask) > torso_roi.shape[0] * torso_roi.shape[1] * 0.2:
                has_vest = True
        
        return has_hardhat, has_vest
    
    def match_worker_to_track(self, new_bbox):
        best_match_id = None
        best_iou = 0.3
        
        x1_new, y1_new, x2_new, y2_new = new_bbox
        area_new = (x2_new - x1_new) * (y2_new - y1_new)
        
        for worker_id, worker in self.workers.items():
            if not worker.is_active():
                continue
            
            x1_old, y1_old, x2_old, y2_old = worker.current_bbox
            x1_i = max(x1_new, x1_old)
            y1_i = max(y1_new, y1_old)
            x2_i = min(x2_new, x2_old)
            y2_i = min(y2_new, y2_old)
            
            if x2_i > x1_i and y2_i > y1_i:
                intersection = (x2_i - x1_i) * (y2_i - y1_i)
                area_old = (x2_old - x1_old) * (y2_old - y1_old)
                iou = intersection / (area_new + area_old - intersection)
                
                if iou > best_iou:
                    best_iou = iou
                    best_match_id = worker_id
        
        return best_match_id, best_iou
    
    def process_frame(self, frame, frame_number=0):
        height, width = frame.shape[:2]
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        self.low_light_mode = avg_brightness < 80
        underground_indicator = "[UNDERGROUND]" if self.is_underground else "[SURFACE]"
        light_status = "[LOW LIGHT]" if self.low_light_mode else "[NORMAL LIGHT]"
        
        results = self.model(frame)
        detections = results.pandas().xyxy[0]
        people = detections[detections['name'] == 'person']
        
        current_detections = []
        new_alerts = []
        
        for _, person in people.iterrows():
            bbox = (person['xmin'], person['ymin'], person['xmax'], person['ymax'])
            has_hardhat, has_vest = self.detect_ppe_on_person(frame, bbox)
            
            matched_id, iou = self.match_worker_to_track(bbox)
            
            if matched_id is not None:
                worker = self.workers[matched_id]
                alerts = worker.update(bbox, has_hardhat, has_vest)
                
                for alert in alerts:
                    violation_info = {
                        "worker_id": worker.worker_id,
                        "type": alert,
                        "time": datetime.now(),
                        "bbox": bbox
                    }
                    new_alerts.append(violation_info)
                    
                    if self.alert_system:
                        alert_msg = self.alert_system.send_alert(
                            alert,
                            worker_id=worker.worker_id,
                            location="underground mine" if self.is_underground else "surface"
                        )
                    
                    self.log_violation_to_db(worker.worker_id, alert, bbox)
                    self.violation_count += 1
                
                current_detections.append(worker)
            else:
                new_worker = WorkerTracker(
                    self.next_worker_id, bbox, has_hardhat, has_vest
                )
                self.workers[self.next_worker_id] = new_worker
                current_detections.append(new_worker)
                self.next_worker_id += 1
        
        workers_to_remove = []
        for worker_id, worker in self.workers.items():
            if not worker.is_active():
                workers_to_remove.append(worker_id)
        for worker_id in workers_to_remove:
            del self.workers[worker_id]
        
        annotated_frame = frame.copy()
        
        cv2.rectangle(annotated_frame, (0, 0), (width, 40), (0, 0, 0), -1)
        cv2.putText(annotated_frame, f"{underground_indicator} | {light_status}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        for worker in current_detections:
            x1, y1, x2, y2 = [int(v) for v in worker.current_bbox]
            is_safe = worker.has_hardhat and worker.has_vest
            
            if is_safe:
                color = (0, 255, 0)
                status_text = "SAFE"
            elif not worker.has_hardhat and not worker.has_vest:
                color = (0, 0, 255)
                status_text = "NO PPE"
            else:
                color = (0, 165, 255)
                status_text = "PARTIAL"
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            (text_w, text_h), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - 25), (x1 + text_w + 10, y1 - 5), color, -1)
            cv2.putText(annotated_frame, status_text, (x1 + 5, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_offset = y2 + 15
            hardhat_marker = "[H]" if worker.has_hardhat else "[X]"
            vest_marker = "[V]" if worker.has_vest else "[X]"
            cv2.putText(annotated_frame, hardhat_marker,
                       (x1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       (0, 255, 0) if worker.has_hardhat else (0, 0, 255), 1)
            cv2.putText(annotated_frame, vest_marker,
                       (x1 + 30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       (0, 255, 0) if worker.has_vest else (0, 0, 255), 1)
        
        safe_count = sum(1 for w in current_detections if w.has_hardhat and w.has_vest)
        cv2.putText(annotated_frame, f"Workers: {len(current_detections)} | Safe: {safe_count} | Violations: {self.violation_count}",
                    (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        self.tracking_history.append({
            "frame": frame_number,
            "timestamp": datetime.now().isoformat(),
            "workers": [w.get_status() for w in current_detections],
            "alerts": new_alerts,
            "total_violations": self.violation_count
        })
        
        self.total_frames_processed += 1
        
        return annotated_frame, {
            "workers": len(current_detections),
            "safe_workers": safe_count,
            "unsafe_workers": len(current_detections) - safe_count,
            "violations_this_frame": len(new_alerts),
            "total_violations": self.violation_count,
            "alerts": new_alerts,
            "low_light_mode": self.low_light_mode,
            "is_underground": self.is_underground
        }
    
    def log_violation_to_db(self, worker_id, violation_type, bbox):
        conn = sqlite3.connect('mineguard.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO ppe_violations (worker_id, violation_type, start_time, location, resolved)
            VALUES (?, ?, ?, ?, ?)
        ''', (str(worker_id), violation_type, datetime.now().isoformat(),
              "underground" if self.is_underground else "surface", 0))
        
        cursor.execute('''
            INSERT INTO alerts_log (alert_time, alert_type, worker_id, message)
            VALUES (?, ?, ?, ?)
        ''', (datetime.now().isoformat(), violation_type, str(worker_id),
              f"Worker {worker_id} removed {violation_type} underground"))
        
        conn.commit()
        conn.close()
    
    def analyze_video_file(self, video_path, output_path=None, alert_on_violation=True):
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return {"error": "Cannot open video file"}
        
        self.workers = {}
        self.violation_count = 0
        self.next_worker_id = 0
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        results = []
        all_alerts = []
        
        print(f"Processing video: {total_frames} frames...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame, analysis = self.process_frame(frame, frame_count)
            
            if writer:
                writer.write(processed_frame)
            
            results.append(analysis)
            if analysis['alerts']:
                all_alerts.extend(analysis['alerts'])
            
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"Progress: {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%)")
        
        cap.release()
        if writer:
            writer.release()
        
        total_violations = self.violation_count
        unique_violation_workers = set(a['worker_id'] for a in all_alerts if 'worker_id' in a)
        
        report = self.generate_safety_report({
            "total_frames": frame_count,
            "duration_seconds": frame_count / fps,
            "total_violations": total_violations,
            "unique_violators": len(unique_violation_workers),
            "alerts": all_alerts,
            "video_path": video_path
        })
        
        return {
            "total_frames": frame_count,
            "duration_seconds": frame_count / fps,
            "total_violations": total_violations,
            "unique_violators": len(unique_violation_workers),
            "alert_count": len(all_alerts),
            "frame_results": results,
            "alerts": all_alerts,
            "report": report
        }
    
    def analyze_live_stream(self, source=0, duration_seconds=60, alert_callback=None):
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            return {"error": "Cannot open video stream"}
        
        self.workers = {}
        self.violation_count = 0
        self.next_worker_id = 0
        
        start_time = datetime.now()
        frames_analyzed = 0
        violations_detected = []
        
        print(f"\n[INFO] Starting live safety monitoring for {duration_seconds} seconds...")
        print("Press 'q' to stop early\n")
        
        while (datetime.now() - start_time).seconds < duration_seconds:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame, analysis = self.process_frame(frame, frames_analyzed)
            
            cv2.imshow("MineGuard Live Safety Monitor - Press 'q' to quit", processed_frame)
            
            if analysis['violations_this_frame'] > 0:
                violations_detected.append({
                    "timestamp": datetime.now().isoformat(),
                    "analysis": analysis
                })
                print(f"[ALERT] {analysis['violations_this_frame']} PPE violation(s) detected at {datetime.now().strftime('%H:%M:%S')}")
                
                if alert_callback:
                    alert_callback(analysis)
            
            frames_analyzed += 1
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Monitoring stopped by user")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        return {
            "duration_seconds": (datetime.now() - start_time).seconds,
            "frames_analyzed": frames_analyzed,
            "total_violations": self.violation_count,
            "violations_per_minute": self.violation_count / (duration_seconds / 60),
            "violation_log": violations_detected
        }
    
    def generate_safety_report(self, video_analysis_results):
        report = {
            "generated_at": datetime.now().isoformat(),
            "mine_environment": "Underground" if self.is_underground else "Surface",
            "summary": {
                "total_duration_seconds": video_analysis_results['duration_seconds'],
                "total_frames_analyzed": video_analysis_results['total_frames'],
                "total_ppe_violations": video_analysis_results['total_violations'],
                "unique_workers_violating": video_analysis_results['unique_violators']
            },
            "ppe_removal_incidents": [],
            "risk_assessment": "LOW",
            "recommendations": []
        }
        
        for alert in video_analysis_results.get('alerts', []):
            if 'REMOVED' in str(alert.get('type', '')):
                report['ppe_removal_incidents'].append({
                    "timestamp": str(alert.get('time', datetime.now())),
                    "worker_id": alert.get('worker_id'),
                    "type": alert.get('type')
                })
        
        violation_rate = video_analysis_results['total_violations'] / max(1, video_analysis_results['duration_seconds'] / 60)
        if violation_rate > 2:
            report['risk_assessment'] = "CRITICAL"
            report['recommendations'].append("IMMEDIATE ACTION REQUIRED: High rate of PPE removal detected")
            report['recommendations'].append("Conduct emergency safety stand-down and retraining")
        elif violation_rate > 0.5:
            report['risk_assessment'] = "HIGH"
            report['recommendations'].append("Increase supervisor presence in work area")
            report['recommendations'].append("Reinforce PPE compliance policy")
        elif violation_rate > 0.1:
            report['risk_assessment'] = "MEDIUM"
            report['recommendations'].append("Continue monitoring and provide refresher training")
        else:
            report['risk_assessment'] = "LOW"
            report['recommendations'].append("Current PPE compliance is good. Maintain vigilance.")
        
        if self.is_underground:
            report['recommendations'].append("Consider improving underground lighting in high-violation areas")
            report['recommendations'].append("Install additional PPE checkpoints at shaft entrances")
        
        conn = sqlite3.connect('mineguard.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO video_analyses (video_path, analysis_date, duration_seconds,
                                        total_frames, total_violations, violation_rate,
                                        risk_assessment, report_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (video_analysis_results.get('video_path', 'live_stream'),
              datetime.now().isoformat(),
              video_analysis_results['duration_seconds'],
              video_analysis_results['total_frames'],
              video_analysis_results['total_violations'],
              violation_rate,
              report['risk_assessment'],
              json.dumps(report)))
        conn.commit()
        conn.close()
        
        return report

def create_demo_video_with_ppe_removal():
    fps = 30
    duration = 15
    total_frames = fps * duration
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('ppe_removal_demo.mp4', fourcc, fps, (640, 480))
    
    worker_x = 320
    has_hardhat = True
    removal_frame = int(fps * 5)
    
    for i in range(total_frames):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        if i > removal_frame:
            frame = frame + 30
        
        cv2.rectangle(frame, (worker_x - 30, 200), (worker_x + 30, 400), (0, 200, 0), -1)
        
        if i >= removal_frame and has_hardhat:
            has_hardhat = False
            print(f"Demo: Worker removes hardhat at frame {i}")
        
        if has_hardhat:
            cv2.circle(frame, (worker_x, 180), 25, (0, 100, 255), -1)
            cv2.putText(frame, "HARDHAT ON", (worker_x - 50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.circle(frame, (worker_x, 180), 25, (100, 100, 100), -1)
            cv2.putText(frame, "HARDHAT REMOVED - ALERT", (worker_x - 80, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.putText(frame, "UNDERGROUND MINE - ZONE A", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        out.write(frame)
    
    out.release()
    print("Demo video created: ppe_removal_demo.mp4")
    print("  - First 5 seconds: Worker wearing hardhat")
    print("  - After 5 seconds: Worker removes hardhat -> ALERT triggered")

if __name__ == "__main__":
    create_demo_video_with_ppe_removal()
    
    analyzer = MiningVideoAnalyzer(enable_alerts=True)
    
    print("\n" + "="*50)
    print("Testing MineGuard AI with PPE Removal Detection")
    print("="*50 + "\n")
    
    results = analyzer.analyze_video_file("ppe_removal_demo.mp4", "analyzed_ppe_demo.mp4")
    
    print("\n" + "="*50)
    print("ANALYSIS COMPLETE")
    print("="*50)
    print(f"Duration: {results['duration_seconds']:.1f} seconds")
    print(f"Total PPE violations detected: {results['total_violations']}")
    print(f"Unique workers with violations: {results['unique_violators']}")
    print(f"Alerts triggered: {results['alert_count']}")
    
    print("\n" + "="*50)
    print("SAFETY REPORT")
    print("="*50)
    print(f"Risk Assessment: {results['report']['risk_assessment']}")
    print("\nRecommendations:")
    for rec in results['report']['recommendations']:
        print(f"  - {rec}")
    
    print("\n[OK] Analyzed video saved as: analyzed_ppe_demo.mp4")