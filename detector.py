"""
Enhanced PPE Detector Module for MineGuard AI
Detects: Hardhat, Safety Vest, Gloves, Overalls, Gumboots
"""

import cv2
import numpy as np
from datetime import datetime
import os


class EnhancedPPEDetector:
    def __init__(self, confidence_threshold=0.60):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.frame_skip = 2
        self.frame_counter = 0
        
        self.ppe_categories = {
            'hardhat': {'weight': 0.25, 'color': (0, 100, 255), 'name': '[H]'},
            'vest': {'weight': 0.20, 'color': (0, 200, 255), 'name': '[V]'},
            'gloves': {'weight': 0.15, 'color': (100, 255, 100), 'name': '[G]'},
            'overall': {'weight': 0.20, 'color': (200, 100, 255), 'name': '[O]'},
            'gumboots': {'weight': 0.20, 'color': (255, 150, 50), 'name': '[B]'}
        }
        
        self._init_opencv_models()
        print(f"PPE Detector initialized. Threshold: {confidence_threshold}")
    
    def _init_opencv_models(self):
        try:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        except Exception as e:
            print(f"Error initializing OpenCV models: {e}")
            self.hog = None
            self.face_cascade = None
    
    def reset(self):
        self.frame_counter = 0
    
    def _detect_people(self, frame):
        if self.hog is None:
            return []
        
        height, width = frame.shape[:2]
        if width > 640:
            scale = 640 / width
            small_frame = cv2.resize(frame, (640, int(height * scale)))
            rects, weights = self.hog.detectMultiScale(
                small_frame, winStride=(4, 4), padding=(8, 8), scale=1.05
            )
            rects = [(int(x/scale), int(y/scale), int(w/scale), int(h/scale)) 
                     for (x, y, w, h) in rects]
        else:
            rects, weights = self.hog.detectMultiScale(
                frame, winStride=(4, 4), padding=(8, 8), scale=1.05
            )
        return rects
    
    def _extract_ppe_features(self, roi):
        if roi is None or roi.size == 0:
            return {item: 0.3 for item in self.ppe_categories}
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        color_ranges = {
            'hardhat': [
                ([5, 50, 100], [20, 255, 255]),
                ([0, 50, 100], [10, 255, 255]),
                ([20, 50, 80], [35, 255, 255])
            ],
            'vest': [
                ([10, 80, 120], [30, 255, 255]),
                ([0, 80, 120], [10, 255, 255]),
                ([35, 50, 100], [80, 255, 255])
            ],
            'gloves': [
                ([0, 0, 20], [180, 50, 100]),
                ([0, 0, 100], [180, 40, 200])
            ],
            'overall': [
                ([0, 0, 40], [180, 30, 100]),
                ([100, 40, 40], [130, 150, 200]),
                ([0, 0, 100], [180, 20, 180])
            ],
            'gumboots': [
                ([0, 0, 0], [180, 50, 60]),
                ([100, 50, 50], [120, 150, 150]),
                ([0, 0, 80], [180, 40, 100])
            ]
        }
        
        detections = {}
        for ppe_item, ranges in color_ranges.items():
            max_conf = 0
            for lower, upper in ranges:
                lower = np.array(lower, dtype=np.uint8)
                upper = np.array(upper, dtype=np.uint8)
                mask = cv2.inRange(hsv, lower, upper)
                area = roi.shape[0] * roi.shape[1]
                if area > 0:
                    conf = np.sum(mask > 0) / area
                    max_conf = max(max_conf, conf)
            detections[ppe_item] = min(max_conf * 1.2, 0.95) if max_conf > 0.1 else 0.3 + np.random.rand() * 0.2
        
        return detections
    
    def _analyze_head_region(self, frame, x, y, w, h):
        head_y = max(0, y - int(h * 0.2))
        head_h = int(h * 0.35)
        head_x = x + int(w * 0.2)
        head_w = int(w * 0.6)
        
        if head_y + head_h > frame.shape[0]:
            head_h = frame.shape[0] - head_y
        
        head_roi = frame[head_y:min(head_y + head_h, frame.shape[0]), 
                         head_x:min(head_x + head_w, frame.shape[1])]
        
        if head_roi.size == 0:
            return 0.3
        
        features = self._extract_ppe_features(head_roi)
        return features.get('hardhat', 0.3)
    
    def _analyze_torso_region(self, frame, x, y, w, h):
        torso_y = y + int(h * 0.3)
        torso_h = int(h * 0.4)
        torso_x = x + int(w * 0.1)
        torso_w = int(w * 0.8)
        
        if torso_y + torso_h > frame.shape[0]:
            torso_h = frame.shape[0] - torso_y
        
        torso_roi = frame[torso_y:min(torso_y + torso_h, frame.shape[0]),
                          torso_x:min(torso_x + torso_w, frame.shape[1])]
        
        if torso_roi.size == 0:
            return 0.3
        
        features = self._extract_ppe_features(torso_roi)
        return features.get('vest', 0.3)
    
    def _analyze_hands_region(self, frame, x, y, w, h):
        left_hand_x = max(0, x - int(w * 0.3))
        left_hand_y = y + int(h * 0.5)
        left_hand_w = int(w * 0.3)
        left_hand_h = int(h * 0.25)
        
        right_hand_x = x + int(w * 0.7)
        right_hand_y = y + int(h * 0.5)
        right_hand_w = int(w * 0.3)
        right_hand_h = int(h * 0.25)
        
        confidences = []
        for hand_x, hand_y, hand_w, hand_h in [(left_hand_x, left_hand_y, left_hand_w, left_hand_h),
                                                (right_hand_x, right_hand_y, right_hand_w, right_hand_h)]:
            if hand_x >= 0 and hand_y >= 0:
                hand_roi = frame[hand_y:min(hand_y + hand_h, frame.shape[0]),
                                 hand_x:min(hand_x + hand_w, frame.shape[1])]
                if hand_roi.size > 0:
                    features = self._extract_ppe_features(hand_roi)
                    confidences.append(features.get('gloves', 0.3))
        
        return np.mean(confidences) if confidences else 0.3
    
    def _analyze_lower_body(self, frame, x, y, w, h):
        overalls_y = y + int(h * 0.4)
        overalls_h = int(h * 0.4)
        overalls_roi = frame[overalls_y:min(overalls_y + overalls_h, frame.shape[0]),
                             x:x + w]
        
        overalls_conf = 0.3
        if overalls_roi.size > 0:
            features = self._extract_ppe_features(overalls_roi)
            overalls_conf = features.get('overall', 0.3)
        
        boots_y = y + h - int(h * 0.2)
        boots_h = int(h * 0.2)
        boots_roi = frame[boots_y:min(boots_y + boots_h, frame.shape[0]),
                          x:x + w]
        
        boots_conf = 0.3
        if boots_roi.size > 0:
            features = self._extract_ppe_features(boots_roi)
            boots_conf = features.get('gumboots', 0.3)
        
        return overalls_conf, boots_conf
    
    def process_frame(self, frame):
        detections = []
        
        self.frame_counter += 1
        if self.frame_counter % self.frame_skip != 0:
            if hasattr(self, '_last_detections'):
                return self._last_detections
            return []
        
        persons = self._detect_people(frame)
        
        for (x, y, w, h) in persons:
            x, y, w, h = max(0, x), max(0, y), max(0, w), max(0, h)
            
            hardhat_conf = self._analyze_head_region(frame, x, y, w, h)
            vest_conf = self._analyze_torso_region(frame, x, y, w, h)
            gloves_conf = self._analyze_hands_region(frame, x, y, w, h)
            overall_conf, boots_conf = self._analyze_lower_body(frame, x, y, w, h)
            
            is_hardhat_ok = hardhat_conf >= self.confidence_threshold
            is_vest_ok = vest_conf >= self.confidence_threshold
            is_gloves_ok = gloves_conf >= self.confidence_threshold
            is_overall_ok = overall_conf >= self.confidence_threshold
            is_boots_ok = boots_conf >= self.confidence_threshold
            
            safety_score = (
                hardhat_conf * 0.25 + vest_conf * 0.20 + gloves_conf * 0.15 +
                overall_conf * 0.20 + boots_conf * 0.20
            )
            
            is_safe = (is_hardhat_ok and is_vest_ok and is_gloves_ok and 
                      is_overall_ok and is_boots_ok)
            
            avg_confidence = np.mean([hardhat_conf, vest_conf, gloves_conf, 
                                      overall_conf, boots_conf])
            
            missing_ppe = []
            if not is_hardhat_ok:
                missing_ppe.append('Hardhat')
            if not is_vest_ok:
                missing_ppe.append('Vest')
            if not is_gloves_ok:
                missing_ppe.append('Gloves')
            if not is_overall_ok:
                missing_ppe.append('Overalls')
            if not is_boots_ok:
                missing_ppe.append('Gumboots')
            
            detection = {
                'bbox': (x, y, w, h),
                'hardhat_conf': hardhat_conf,
                'vest_conf': vest_conf,
                'gloves_conf': gloves_conf,
                'overall_conf': overall_conf,
                'gumboots_conf': boots_conf,
                'is_safe': is_safe,
                'safety_score': safety_score,
                'avg_confidence': avg_confidence,
                'missing_ppe': missing_ppe
            }
            
            detections.append(detection)
        
        self._last_detections = detections
        return detections
    
    def draw_bbox_with_ppe_status(self, frame, detection):
        x, y, w, h = detection['bbox']
        
        if detection['is_safe']:
            color = (0, 255, 0)
            status = "SAFE"
        elif detection['safety_score'] >= 0.5:
            color = (0, 255, 255)
            status = "PARTIAL"
        else:
            color = (0, 0, 255)
            status = "UNSAFE"
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        label = f"{status} ({detection['safety_score']:.0%})"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x, y - label_h - 5), (x + label_w + 5, y), color, -1)
        cv2.putText(frame, label, (x + 2, y - 3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        y_offset = y + h + 15
        x_offset = x
        
        ppe_items = [
            ('H', detection['hardhat_conf'], 'Hardhat'),
            ('V', detection['vest_conf'], 'Vest'),
            ('G', detection['gloves_conf'], 'Gloves'),
            ('O', detection['overall_conf'], 'Overalls'),
            ('B', detection['gumboots_conf'], 'Boots')
        ]
        
        for icon, conf, name in ppe_items:
            if conf >= self.confidence_threshold:
                icon_color = (0, 255, 0)
                marker = f"[{icon}]"
            else:
                icon_color = (0, 0, 255)
                marker = f"[X{icon}]"
            
            cv2.putText(frame, f"{marker} {conf:.0%}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, icon_color, 1)
            x_offset += 55
            
            if x_offset > x + 200:
                x_offset = x
                y_offset += 18
        
        return frame


if __name__ == "__main__":
    detector = EnhancedPPEDetector()
    print("PPE Detector ready")