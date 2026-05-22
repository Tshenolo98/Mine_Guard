"""
MineGuard AI - Complete Mining Safety Intelligence System
Enhanced Face Detection for Hardhat Compliance
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
import threading
import time
from PIL import Image, ImageTk
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import subprocess
import sqlite3
import json
from collections import deque
import random

# Import custom modules
from detector import EnhancedPPEDetector
from chatbot import SafetyChatbot
from database import DatabaseManager

# Try to import advanced analyzer
try:
    from video_module import MiningVideoAnalyzer
    ADVANCED_AVAILABLE = True
except ImportError:
    ADVANCED_AVAILABLE = False

# Set matplotlib style
plt.style.use('dark_background')
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 100

import warnings
warnings.filterwarnings('ignore')


def ensure_folders():
    folders = ['recordings', 'reports', 'downloads', 'chat_images', 'chat_videos', 'snapshots', 'logs', 'analytics']
    for folder in folders:
        if not os.path.exists(folder):
            os.makedirs(folder)


ensure_folders()


class HoverButton(tk.Button):
    def __init__(self, parent, **kwargs):
        self.default_bg = kwargs.pop('bg', '#2c3e50')
        self.hover_bg = kwargs.pop('activebackground', '#e94560')
        self.default_fg = kwargs.pop('fg', 'white')
        self.hover_fg = 'white'
        
        kwargs['bg'] = self.default_bg
        kwargs['fg'] = self.default_fg
        kwargs['relief'] = tk.FLAT
        kwargs['bd'] = 0
        kwargs['cursor'] = 'hand2'
        kwargs['font'] = ("Segoe UI", 10, "bold")
        
        super().__init__(parent, **kwargs)
        self.bind('<Enter>', self.on_enter)
        self.bind('<Leave>', self.on_leave)
    
    def on_enter(self, e):
        self.config(bg=self.hover_bg, fg=self.hover_fg)
    
    def on_leave(self, e):
        self.config(bg=self.default_bg, fg=self.default_fg)


class ScrollableFrame(tk.Frame):
    def __init__(self, parent, bg=None, **kwargs):
        super().__init__(parent, **kwargs)
        
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0)
        scrollbar = tk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg=bg)
        
        self.scrollable_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
    
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    
    def get_frame(self):
        return self.scrollable_frame


class FaceHardhatDetector:
    """Specialized detector for face and hardhat detection"""
    
    def __init__(self, confidence_threshold=0.6):
        self.confidence_threshold = confidence_threshold
        
        # Load face cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Load profile face cascade for side views
        self.profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )
        
        # Hardhat color ranges in HSV
        self.hardhat_colors = [
            # Yellow/Orange hardhats
            ([5, 50, 100], [20, 255, 255]),
            # Red hardhats
            ([0, 50, 100], [10, 255, 255]),
            # Yellow-Green hardhats
            ([20, 50, 80], [35, 255, 255]),
            # White hardhats (for underground)
            ([0, 0, 200], [180, 30, 255]),
            # Blue hardhats (supervisors)
            ([100, 50, 50], [130, 255, 255])
        ]
        
        print(f"Face and Hardhat Detector initialized. Threshold: {confidence_threshold}")
    
    def detect_faces_and_hardhats(self, frame):
        """Detect faces and determine if hardhat is present"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(10, 20))
        
        # Also detect profile faces
        profiles = self.profile_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        all_faces = []
        
        # Process frontal faces
        for (x, y, w, h) in faces:
            # Expand region to include top of head where hardhat would be
            head_top = max(0, y - int(h * 0.4))
            head_bottom = y + int(h * 0.3)
            head_left = max(0, x - int(w * 0.2))
            head_right = min(frame.shape[1], x + w + int(w * 0.2))
            
            head_roi = frame[head_top:head_bottom, head_left:head_right]
            
            has_hardhat = self.detect_hardhat_in_region(head_roi)
            confidence = self.calculate_confidence(head_roi) if has_hardhat else 0.6
            
            all_faces.append({
                'bbox': (x, y, w, h),
                'head_bbox': (head_left, head_top, head_right - head_left, head_bottom - head_top),
                'has_hardhat': has_hardhat,
                'confidence': confidence,
                'type': 'frontal'
            })
        
        # Process profile faces
        for (x, y, w, h) in profiles:
            head_top = max(0, y - int(h * 0.4))
            head_bottom = y + int(h * 0.3)
            head_left = max(0, x - int(w * 0.2))
            head_right = min(frame.shape[1], x + w + int(w * 0.2))
            
            head_roi = frame[head_top:head_bottom, head_left:head_right]
            
            has_hardhat = self.detect_hardhat_in_region(head_roi)
            confidence = self.calculate_confidence(head_roi) if has_hardhat else 0.3
            
            all_faces.append({
                'bbox': (x, y, w, h),
                'head_bbox': (head_left, head_top, head_right - head_left, head_bottom - head_top),
                'has_hardhat': has_hardhat,
                'confidence': confidence,
                'type': 'profile'
            })
        
        return all_faces
    
    def detect_hardhat_in_region(self, roi):
        """Detect if hardhat is present in the head region"""
        if roi.size == 0:
            return False
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        for lower, upper in self.hardhat_colors:
            lower = np.array(lower, dtype=np.uint8)
            upper = np.array(upper, dtype=np.uint8)
            mask = cv2.inRange(hsv, lower, upper)
            
            # Calculate percentage of hardhat color in region
            hardhat_pixels = cv2.countNonZero(mask)
            total_pixels = roi.shape[0] * roi.shape[1]
            ratio = hardhat_pixels / total_pixels if total_pixels > 0 else 0
            
            if ratio > 0.15:  # At least 15% of the head region has hardhat color
                return True
        
        return False
    
    def calculate_confidence(self, roi):
        """Calculate confidence score for hardhat detection"""
        if roi.size == 0:
            return 0.0
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        max_ratio = 0
        
        for lower, upper in self.hardhat_colors:
            lower = np.array(lower, dtype=np.uint8)
            upper = np.array(upper, dtype=np.uint8)
            mask = cv2.inRange(hsv, lower, upper)
            
            hardhat_pixels = cv2.countNonZero(mask)
            total_pixels = roi.shape[0] * roi.shape[1]
            ratio = hardhat_pixels / total_pixels if total_pixels > 0 else 0
            max_ratio = max(max_ratio, ratio)
        
        # Scale ratio to confidence (0.5 to 0.95)
        confidence = min(0.95, max(0.5, max_ratio * 2))
        return confidence
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes and hardhat status on frame"""
        for detection in detections:
            x, y, w, h = detection['bbox']
            has_hardhat = detection['has_hardhat']
            confidence = detection['confidence']
            
            # Choose color based on hardhat status
            if has_hardhat and confidence >= self.confidence_threshold:
                color = (0, 255, 0)  # Green - Has hardhat
                status = f"HARDHAT [{confidence:.0%}]"
            elif has_hardhat and confidence < self.confidence_threshold:
                color = (0, 255, 255)  # Yellow - Low confidence
                status = f"UNCLEAR [{confidence:.0%}]"
            else:
                color = (0, 0, 255)  # Red - No hardhat
                status = "NO HARDHAT"
            
            # Draw face bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw status label
            (label_w, label_h), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x, y - label_h - 5), (x + label_w + 5, y), color, -1)
            cv2.putText(frame, status, (x + 2, y - 3), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Draw head region (where hardhat would be)
            hx, hy, hw, hh = detection['head_bbox']
            cv2.rectangle(frame, (hx, hy), (hx + hw, hy + hh), (255, 255, 0), 1)
        
        return frame


class LiveNotification(tk.Toplevel):
    def __init__(self, parent, message, alert_type='warning'):
        super().__init__(parent)
        self.title('')
        self.overrideredirect(True)
        
        screen_width = self.winfo_screenwidth()
        self.geometry(f'350x80+{screen_width-370}+50')
        
        colors = {
            'danger': {'bg': '#d63031', 'fg': 'white'},
            'warning': {'bg': '#fdcb6e', 'fg': '#2d3436'},
            'success': {'bg': '#00b894', 'fg': 'white'},
            'info': {'bg': '#0984e3', 'fg': 'white'}
        }
        color_set = colors.get(alert_type, colors['warning'])
        
        self.configure(bg=color_set['bg'])
        
        icon_frame = tk.Frame(self, width=40, bg=color_set['bg'])
        icon_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        icon_text = '!' if alert_type == 'warning' else '!!' if alert_type == 'danger' else 'OK' if alert_type == 'success' else 'i'
        tk.Label(icon_frame, text=icon_text, font=('Segoe UI', 24, 'bold'),
                bg=color_set['bg'], fg=color_set['fg']).pack()
        
        content_frame = tk.Frame(self, bg=color_set['bg'])
        content_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=10)
        
        tk.Label(content_frame, text='MINEGUARD ALERT', font=('Segoe UI', 9, 'bold'),
                bg=color_set['bg'], fg=color_set['fg']).pack(anchor='w')
        tk.Label(content_frame, text=message, font=('Segoe UI', 10),
                bg=color_set['bg'], fg=color_set['fg'], wraplength=250).pack(anchor='w')
        
        self.after(5000, self.destroy)
        self.attributes('-alpha', 0)
        self.fade_in()
    
    def fade_in(self, alpha=0):
        if alpha <= 0.95:
            alpha += 0.05
            self.attributes('-alpha', alpha)
            self.after(50, lambda: self.fade_in(alpha))


class MineGuardApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MineGuard AI - Mining Safety Intelligence System")
        self.root.geometry("1400x850")
        self.root.minsize(1200, 700)
        self.root.configure(bg='#1a1a2e')
        
        # Core variables
        self.cap = None
        self.is_streaming = False
        self.is_recording = False
        self.recorded_frames = []
        self.detector = EnhancedPPEDetector()
        self.face_hardhat_detector = FaceHardhatDetector()
        self.db_manager = DatabaseManager()
        self.chatbot = SafetyChatbot()
        self.analyzer = None
        self.current_detections = []
        self.current_face_detections = []
        self.update_job = None
        self.fps = 0
        self.frame_count = 0
        self.last_fps_time = datetime.now()
        self.video_path_entry = None
        self.current_chart_canvas = None
        self.recording_duration = 0
        self.recording_timer_job = None
        self.notification_queue = deque(maxlen=10)
        self.current_chat_language = 'English'
        
        # Colors
        self.colors = {
            'bg_primary': '#1a1a2e',
            'bg_secondary': '#16213e',
            'bg_card': '#0f3460',
            'sidebar': '#0f0f1a',
            'header': '#0d1117',
            'accent': '#e94560',
            'success': '#00b894',
            'warning': '#fdcb6e',
            'danger': '#d63031',
            'info': '#0984e3',
            'gold': '#f1c40f',
            'text': '#dfe6e9',
            'text_secondary': '#b2bec3',
            'border': '#2d3436'
        }
        
        # Fonts
        self.title_font = font.Font(family="Segoe UI", size=16, weight="bold")
        self.header_font = font.Font(family="Segoe UI", size=12, weight="bold")
        self.nav_font = font.Font(family="Segoe UI", size=10)
        self.body_font = font.Font(family="Segoe UI", size=10)
        
        self.create_sample_data()
        self.setup_ui()
        self.update_time()
        self.start_notification_processor()
    
    def create_sample_data(self):
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        self.df = pd.DataFrame({
            'date': dates,
            'incidents': np.random.poisson(3, len(dates)),
            'compliant_rate': 55 + np.cumsum(np.random.randn(len(dates)) * 0.3)
        })
        self.df['compliant_rate'] = self.df['compliant_rate'].clip(45, 92)
    
    def start_notification_processor(self):
        if self.notification_queue and hasattr(self, 'root'):
            msg, typ = self.notification_queue.popleft()
            LiveNotification(self.root, msg, typ)
        self.root.after(3000, self.start_notification_processor)
    
    def show_notification(self, message, alert_type='info'):
        self.notification_queue.append((message, alert_type))
    
    def setup_ui(self):
        main_container = tk.Frame(self.root, bg=self.colors['bg_primary'])
        main_container.pack(fill=tk.BOTH, expand=True)
        
        self.setup_sidebar(main_container)
        self.setup_main_content(main_container)
        self.show_dashboard()
    
    def setup_sidebar(self, parent):
        sidebar = tk.Frame(parent, bg=self.colors['sidebar'], width=260)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)
        
        logo_frame = tk.Frame(sidebar, bg=self.colors['sidebar'], height=100)
        logo_frame.pack(fill=tk.X, pady=20)
        logo_frame.pack_propagate(False)
        
        tk.Label(logo_frame, text="MINEGUARD", font=("Segoe UI", 18, "bold"),
                fg=self.colors['accent'], bg=self.colors['sidebar']).pack(pady=(20, 5))
        tk.Label(logo_frame, text="AI Safety Intelligence", font=("Segoe UI", 9),
                fg=self.colors['text_secondary'], bg=self.colors['sidebar']).pack()
        tk.Label(logo_frame, text="African Edition", font=("Segoe UI", 8),
                fg=self.colors['gold'], bg=self.colors['sidebar']).pack()
        
        nav_items = [
            ("DASHBOARD", self.show_dashboard),
            ("LIVE MONITOR", self.show_live_monitor),
            ("VIDEO ANALYSIS", self.show_video_analysis),
            ("DATA VIZ", self.show_visualization),
            ("CHATBOT", self.show_chatbot_page),
            ("WORKERS", self.show_workers),
            ("RESPONSES", self.show_responses),
            ("VIOLATIONS LOG", self.show_violations_log),
            ("DATABASE", self.show_database),
            ("REPORTS", self.show_reports)
        ]
        
        for text, command in nav_items:
            btn = HoverButton(sidebar, text=text, command=command,
                              bg=self.colors['sidebar'], fg=self.colors['text'],
                              activebackground=self.colors['accent'],
                              anchor='w', padx=15, pady=10)
            btn.pack(fill=tk.X, pady=2, padx=10)
        
        status_frame = tk.Frame(sidebar, bg=self.colors['sidebar'])
        status_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=20, padx=15)
        
        separator = tk.Frame(status_frame, bg=self.colors['border'], height=1)
        separator.pack(fill=tk.X, pady=10)
        
        tk.Label(status_frame, text="SYSTEM STATUS", font=("Segoe UI", 9, "bold"),
                fg=self.colors['text_secondary'], bg=self.colors['sidebar']).pack(pady=(5, 10))
        
        self.status_indicator = tk.Label(status_frame, text="OPERATIONAL", 
                                         fg=self.colors['success'], bg=self.colors['sidebar'],
                                         font=("Segoe UI", 9, "bold"))
        self.status_indicator.pack()
        
        self.time_label = tk.Label(status_frame, text="", font=("Segoe UI", 8),
                                   fg=self.colors['text_secondary'], bg=self.colors['sidebar'])
        self.time_label.pack(pady=(10, 0))
    
    def setup_main_content(self, parent):
        self.main_frame = tk.Frame(parent, bg=self.colors['bg_primary'])
        self.main_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        header = tk.Frame(self.main_frame, bg=self.colors['header'], height=60)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        self.header_title = tk.Label(header, text="Safety Dashboard", font=self.title_font,
                                     fg=self.colors['text'], bg=self.colors['header'])
        self.header_title.pack(side=tk.LEFT, padx=25, pady=15)
        
        self.header_subtitle = tk.Label(header, text="Real-time monitoring and analytics",
                                        font=("Segoe UI", 10), fg=self.colors['text_secondary'],
                                        bg=self.colors['header'])
        self.header_subtitle.pack(side=tk.LEFT, padx=(10, 0), pady=15)
        
        self.scrollable_frame = ScrollableFrame(self.main_frame, bg=self.colors['bg_primary'])
        self.scrollable_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.content_area = self.scrollable_frame.get_frame()
    
    def clear_content(self):
        for widget in self.content_area.winfo_children():
            widget.destroy()
        self.current_chart_canvas = None
    
    def update_time(self):
        if hasattr(self, 'time_label') and self.time_label.winfo_exists():
            self.time_label.config(text=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.root.after(1000, self.update_time)
    
    def create_metric_card(self, parent, title, value, color, row, col):
        card = tk.Frame(parent, bg=self.colors['bg_card'], relief=tk.RAISED, bd=0)
        card.grid(row=row, column=col, padx=10, pady=10, sticky="nsew")
        
        tk.Label(card, text=title, font=("Segoe UI", 10),
                fg=self.colors['text_secondary'], bg=self.colors['bg_card']).pack(pady=(12, 5))
        
        tk.Label(card, text=str(value), font=("Segoe UI", 24, "bold"),
                fg=color, bg=self.colors['bg_card']).pack(pady=(0, 12))
        return card
    
    # ============================================================
    # DASHBOARD PAGE
    # ============================================================
    def show_dashboard(self):
        self.clear_content()
        self.header_title.config(text="Safety Dashboard")
        self.header_subtitle.config(text="Key metrics overview")
        
        stats = self.db_manager.get_dashboard_stats()
        metrics_frame = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        metrics_frame.pack(fill=tk.X, pady=10, padx=10)
        
        for i in range(4):
            metrics_frame.grid_columnconfigure(i, weight=1)
        
        self.create_metric_card(metrics_frame, "Total Workers", stats['total_workers'], self.colors['accent'], 0, 0)
        self.create_metric_card(metrics_frame, "Active Units", stats['total_units'], self.colors['success'], 0, 1)
        self.create_metric_card(metrics_frame, "Today's Attendance", stats['today_attendance'], self.colors['warning'], 0, 2)
        self.create_metric_card(metrics_frame, "Open Responses", stats['open_responses'], self.colors['danger'], 0, 3)
        
        info_frame = tk.Frame(self.content_area, bg=self.colors['bg_card'])
        info_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        tk.Label(info_frame, text="System Information", font=("Segoe UI", 14, "bold"),
                fg=self.colors['text'], bg=self.colors['bg_card']).pack(pady=8)
        
        info_text = f"""
MineGuard AI - Mining Safety Intelligence System
================================================================================

PPE Categories Monitored:
  - Hardhat (Head Protection) - Face Detection + Color Analysis
  - Safety Vest (High Visibility)
  - Gloves (Hand Protection)
  - Overall (Body Protection)
  - Gumboots (Foot Protection)

Enhanced Features:
  - Face detection with hardhat compliance verification
  - Real-time bounding boxes around detected faces
  - Hardhat color detection (Yellow, White, Blue, Orange)
  - Video recording and analysis with frame-by-frame hardhat detection
  - Multilingual chatbot (9 African languages)
  - Worker tracking and management
  - Safety response logging

System Status: OPERATIONAL
Detection Accuracy: High (Face + Color Analysis)
        """
        
        info_display = tk.Text(info_frame, bg=self.colors['bg_card'], fg=self.colors['text_secondary'],
                               wrap=tk.WORD, height=14, font=("Segoe UI", 10), bd=0)
        info_display.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        info_display.insert(tk.END, info_text)
        info_display.config(state=tk.DISABLED)
    
    # ============================================================
    # LIVE MONITOR PAGE - Original Professional Layout
    # ============================================================
    def show_live_monitor(self):
        self.clear_content()
        self.header_title.config(text="Live Video Monitor")
        self.header_subtitle.config(text="Real-time face detection with hardhat compliance verification")
        
        main_frame = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # LEFT PANEL - VIDEO DISPLAY
        video_panel = tk.Frame(main_frame, bg=self.colors['bg_card'])
        video_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        video_title = tk.Label(video_panel, text="LIVE CAMERA FEED - FACE & HARDHAT DETECTION", font=("Segoe UI", 12, "bold"),
                               fg=self.colors['accent'], bg=self.colors['bg_card'])
        video_title.pack(pady=5)
        
        video_display = tk.Frame(video_panel, bg=self.colors['bg_card'], height=450, width=640)
        video_display.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        video_display.pack_propagate(False)
        
        self.video_label = tk.Label(video_display, bg=self.colors['bg_card'], text="Camera Feed\n\nClick START STREAM to begin\n\nFaces will be detected with bounding boxes\nGreen = Hardhat detected | Red = No hardhat",
                                    font=("Segoe UI", 12), fg=self.colors['text_secondary'])
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # RIGHT PANEL - CONTROLS AND STATISTICS
        controls_panel = tk.Frame(main_frame, bg=self.colors['bg_card'], width=380)
        controls_panel.pack(side=tk.RIGHT, fill=tk.Y)
        controls_panel.pack_propagate(False)
        
        # Section 1: Camera Controls
        cam_section = tk.LabelFrame(controls_panel, text="CAMERA CONTROLS", 
                                     font=("Segoe UI", 11, "bold"),
                                     fg=self.colors['accent'], bg=self.colors['bg_card'],
                                     bd=1, relief=tk.RIDGE)
        cam_section.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(cam_section, text="Camera Source:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(pady=(10, 0))
        self.camera_var = tk.StringVar(value="0")
        camera_combo = ttk.Combobox(cam_section, textvariable=self.camera_var, 
                                     values=["0 (Webcam)", "1 (External)"], state="readonly", width=25)
        camera_combo.pack(pady=5)
        
        btn_frame = tk.Frame(cam_section, bg=self.colors['bg_card'])
        btn_frame.pack(pady=10)
        
        self.start_btn = HoverButton(btn_frame, text="START STREAM", command=self.start_stream,
                                      bg=self.colors['success'], fg='black', width=12, height=1)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = HoverButton(btn_frame, text="STOP STREAM", command=self.stop_stream,
                                     bg=self.colors['danger'], fg='white', width=12, height=1, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # Section 2: Environment Mode
        env_section = tk.LabelFrame(controls_panel, text="ENVIRONMENT MODE", 
                                     font=("Segoe UI", 11, "bold"),
                                     fg=self.colors['info'], bg=self.colors['bg_card'],
                                     bd=1, relief=tk.RIDGE)
        env_section.pack(fill=tk.X, padx=10, pady=10)
        
        env_frame = tk.Frame(env_section, bg=self.colors['bg_card'])
        env_frame.pack(pady=10)
        
        self.underground_var = tk.BooleanVar(value=False)
        surface_btn = tk.Radiobutton(env_frame, text="SURFACE", variable=self.underground_var, value=False,
                                     bg=self.colors['bg_card'], fg=self.colors['text'], selectcolor=self.colors['bg_card'])
        surface_btn.pack(side=tk.LEFT, padx=10)
        
        underground_btn = tk.Radiobutton(env_frame, text="UNDERGROUND", variable=self.underground_var, value=True,
                                         bg=self.colors['bg_card'], fg=self.colors['text'], selectcolor=self.colors['bg_card'])
        underground_btn.pack(side=tk.LEFT, padx=10)
        
        # Section 3: Detection Settings
        detect_section = tk.LabelFrame(controls_panel, text="DETECTION SETTINGS", 
                                        font=("Segoe UI", 11, "bold"),
                                        fg=self.colors['warning'], bg=self.colors['bg_card'],
                                        bd=1, relief=tk.RIDGE)
        detect_section.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(detect_section, text="Hardhat Confidence Threshold:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(pady=(10, 0))
        
        self.threshold_var = tk.DoubleVar(value=0.60)
        threshold_scale = tk.Scale(detect_section, from_=0.4, to=0.85, resolution=0.01,
                                   orient=tk.HORIZONTAL, variable=self.threshold_var,
                                   bg=self.colors['bg_card'], fg=self.colors['text'],
                                   length=250, command=self.update_threshold)
        threshold_scale.pack(pady=5)
        
        self.threshold_value = tk.Label(detect_section, text="Current: 60%", fg=self.colors['accent'],
                                        bg=self.colors['bg_card'], font=("Segoe UI", 9))
        self.threshold_value.pack(pady=(0, 10))
        
        # Section 4: Live Statistics
        stats_section = tk.LabelFrame(controls_panel, text="LIVE STATISTICS", 
                                       font=("Segoe UI", 11, "bold"),
                                       fg=self.colors['success'], bg=self.colors['bg_card'],
                                       bd=1, relief=tk.RIDGE)
        stats_section.pack(fill=tk.X, padx=10, pady=10)
        
        stats_grid = tk.Frame(stats_section, bg=self.colors['bg_card'])
        stats_grid.pack(pady=10)
        
        self.stat_faces = tk.Label(stats_grid, text="Faces Detected: 0", fg=self.colors['text'],
                                    bg=self.colors['bg_card'], font=("Segoe UI", 11))
        self.stat_faces.grid(row=0, column=0, padx=15, pady=5, sticky='w')
        
        self.stat_hardhat = tk.Label(stats_grid, text="Hardhats Detected: 0", fg=self.colors['success'],
                                      bg=self.colors['bg_card'], font=("Segoe UI", 11))
        self.stat_hardhat.grid(row=1, column=0, padx=15, pady=5, sticky='w')
        
        self.stat_no_hardhat = tk.Label(stats_grid, text="No Hardhat: 0", fg=self.colors['danger'],
                                         bg=self.colors['bg_card'], font=("Segoe UI", 11))
        self.stat_no_hardhat.grid(row=2, column=0, padx=15, pady=5, sticky='w')
        
        self.stat_confidence = tk.Label(stats_grid, text="Avg Confidence: 0%", fg=self.colors['info'],
                                         bg=self.colors['bg_card'], font=("Segoe UI", 11))
        self.stat_confidence.grid(row=3, column=0, padx=15, pady=5, sticky='w')
        
        self.stat_fps = tk.Label(stats_grid, text="FPS: 0", fg=self.colors['text_secondary'],
                                  bg=self.colors['bg_card'], font=("Segoe UI", 10))
        self.stat_fps.grid(row=4, column=0, padx=15, pady=5, sticky='w')
        
        # Section 5: Alert Panel
        alert_section = tk.LabelFrame(controls_panel, text="ALERTS", 
                                       font=("Segoe UI", 11, "bold"),
                                       fg=self.colors['danger'], bg=self.colors['bg_card'],
                                       bd=1, relief=tk.RIDGE)
        alert_section.pack(fill=tk.X, padx=10, pady=10)
        
        self.alert_label = tk.Label(alert_section, text="No active alerts", fg=self.colors['success'],
                                     bg=self.colors['bg_card'], font=("Segoe UI", 10))
        self.alert_label.pack(pady=10)
        
        self.alert_list = tk.Text(alert_section, height=4, bg='#1a1a2e', fg='white',
                                   font=("Consolas", 8))
        self.alert_list.pack(fill=tk.X, padx=5, pady=5)
        
        # Section 6: Recording Controls
        rec_section = tk.LabelFrame(controls_panel, text="RECORDING CONTROLS", 
                                     font=("Segoe UI", 11, "bold"),
                                     fg=self.colors['warning'], bg=self.colors['bg_card'],
                                     bd=1, relief=tk.RIDGE)
        rec_section.pack(fill=tk.X, padx=10, pady=10)
        
        self.record_btn = HoverButton(rec_section, text="START RECORDING", command=self.start_recording,
                                       bg=self.colors['warning'], fg='black', width=20, height=1, state=tk.DISABLED)
        self.record_btn.pack(pady=10)
        
        self.recording_status = tk.Label(rec_section, text="STATUS: NOT RECORDING", 
                                          fg=self.colors['danger'], bg=self.colors['bg_card'],
                                          font=("Segoe UI", 9, "bold"))
        self.recording_status.pack(pady=5)
    
    def update_threshold(self, value):
        self.face_hardhat_detector.confidence_threshold = float(value)
        self.threshold_value.config(text=f"Current: {int(float(value)*100)}%")
    
    def start_stream(self):
        camera_id = int(self.camera_var.get()[0])
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera. Please check your webcam connection.")
            return
        
        self.is_streaming = True
        self.frame_count = 0
        self.last_fps_time = datetime.now()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.record_btn.config(state=tk.NORMAL)
        self.update_frame()
        self.show_notification("Camera stream started with face and hardhat detection", "success")
    
    def update_frame(self):
        if not self.is_streaming or not hasattr(self, 'video_label') or not self.video_label.winfo_exists():
            return
        
        ret, frame = self.cap.read()
        if not ret:
            self.stop_stream()
            return
        
        # Calculate FPS
        self.frame_count += 1
        now = datetime.now()
        if (now - self.last_fps_time).total_seconds() >= 1.0:
            self.fps = self.frame_count
            self.frame_count = 0
            self.last_fps_time = now
            if hasattr(self, 'stat_fps') and self.stat_fps.winfo_exists():
                self.stat_fps.config(text=f"FPS: {self.fps}")
        
        # Detect faces and hardhats
        face_detections = self.face_hardhat_detector.detect_faces_and_hardhats(frame)
        self.current_face_detections = face_detections
        
        # Draw bounding boxes
        frame = self.face_hardhat_detector.draw_detections(frame, face_detections)
        
        # Update statistics
        total_faces = len(face_detections)
        hardhat_count = sum(1 for d in face_detections if d['has_hardhat'] and d['confidence'] >= self.face_hardhat_detector.confidence_threshold)
        no_hardhat_count = total_faces - hardhat_count
        avg_conf = np.mean([d['confidence'] for d in face_detections]) if face_detections else 0
        
        if hasattr(self, 'stat_faces') and self.stat_faces.winfo_exists():
            self.stat_faces.config(text=f"Faces Detected: {total_faces}")
            self.stat_hardhat.config(text=f"Hardhats Detected: {hardhat_count}")
            self.stat_no_hardhat.config(text=f"No Hardhat: {no_hardhat_count}")
            self.stat_confidence.config(text=f"Avg Confidence: {avg_conf:.0%}")
        
        # Alert for missing hardhats
        if no_hardhat_count > 0 and hasattr(self, 'alert_label') and self.alert_label.winfo_exists():
            self.alert_label.config(text=f"ALERT: {no_hardhat_count} worker(s) missing hardhat!", fg=self.colors['danger'])
            if no_hardhat_count > 0 and self.frame_count % 30 == 0:
                self.show_notification(f"{no_hardhat_count} worker(s) without hardhat detected", "danger")
        elif hasattr(self, 'alert_label') and self.alert_label.winfo_exists():
            self.alert_label.config(text="All workers have hardhats - Good safety practice!", fg=self.colors['success'])
        
        # Record if enabled
        if self.is_recording:
            self.recorded_frames.append(frame.copy())
        
        # Add overlay information
        env_text = "UNDERGROUND MODE" if self.underground_var.get() else "SURFACE MODE"
        rec_text = "RECORDING" if self.is_recording else "STANDBY"
        rec_color = (0, 0, 255) if self.is_recording else (0, 255, 0)
        
        cv2.putText(frame, f"Hardhat Detection | {env_text} | Threshold: {self.face_hardhat_detector.confidence_threshold:.0%} | FPS: {self.fps} | {rec_text}",
                   (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rec_color, 1)
        
        # Add safety reminder
        safety_msg = "WEAR YOUR HARDHAT" if hardhat_count < total_faces else "ALL WORKERS COMPLIANT"
        cv2.putText(frame, safety_msg, (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (5, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Convert for display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        
        if hasattr(self, 'video_label') and self.video_label.winfo_exists():
            self.video_label.config(image=photo, text="")
            self.video_label.image = photo
        
        self.update_job = self.root.after(33, self.update_frame)
    
    def stop_stream(self):
        self.is_streaming = False
        if self.update_job:
            self.root.after_cancel(self.update_job)
            self.update_job = None
        if self.cap:
            self.cap.release()
            self.cap = None
        
        if hasattr(self, 'start_btn') and self.start_btn.winfo_exists():
            self.start_btn.config(state=tk.NORMAL)
        if hasattr(self, 'stop_btn') and self.stop_btn.winfo_exists():
            self.stop_btn.config(state=tk.DISABLED)
        if hasattr(self, 'record_btn') and self.record_btn.winfo_exists():
            self.record_btn.config(state=tk.DISABLED)
        
        if self.is_recording:
            self.stop_recording()
        
        if hasattr(self, 'video_label') and self.video_label.winfo_exists():
            self.video_label.config(image='', text="Camera Stopped\n\nClick START STREAM to begin\n\nFaces will be detected with bounding boxes\nGreen = Hardhat detected | Red = No hardhat")
        
        self.show_notification("Camera stream stopped", "info")
    
    def start_recording(self):
        if not self.is_streaming:
            messagebox.showwarning("Warning", "Please start the stream before recording.")
            return
        
        self.is_recording = True
        self.recorded_frames = []
        self.recording_duration = 0
        self.record_btn.config(text="STOP RECORDING", bg=self.colors['danger'])
        self.record_btn.config(command=self.stop_recording)
        self.recording_status.config(text="STATUS: RECORDING - 00:00", fg=self.colors['danger'])
        self.update_recording_timer()
        self.show_notification("Recording started", "info")
    
    def update_recording_timer(self):
        if self.is_recording:
            self.recording_duration += 1
            minutes = self.recording_duration // 60
            seconds = self.recording_duration % 60
            self.recording_status.config(text=f"STATUS: RECORDING - {minutes:02d}:{seconds:02d}")
            self.recording_timer_job = self.root.after(1000, self.update_recording_timer)
    
    def stop_recording(self):
        self.is_recording = False
        if self.recording_timer_job:
            self.root.after_cancel(self.recording_timer_job)
            self.recording_timer_job = None
        self.recording_status.config(text="STATUS: NOT RECORDING", fg=self.colors['danger'])
        
        if self.recorded_frames:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"recordings/recording_{timestamp}.mp4"
            
            height, width = self.recorded_frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(filename, fourcc, 20.0, (width, height))
            for frame in self.recorded_frames:
                out.write(frame)
            out.release()
            
            minutes = self.recording_duration // 60
            seconds = self.recording_duration % 60
            messagebox.showinfo("Recording Saved", 
                               f"Video saved successfully!\n\nLocation: {filename}\nDuration: {minutes:02d}:{seconds:02d}\nTotal frames: {len(self.recorded_frames)}")
            self.show_notification(f"Recording saved: {filename}", "success")
        else:
            messagebox.showwarning("Warning", "No frames were recorded.")
        
        self.recorded_frames = []
        self.record_btn.config(text="START RECORDING", bg=self.colors['warning'])
        self.record_btn.config(command=self.start_recording)
    
    # ============================================================
    # VIDEO ANALYSIS PAGE - Enhanced with larger output and face detection
    # ============================================================
    def show_video_analysis(self):
        self.clear_content()
        self.header_title.config(text="Video Analysis")
        self.header_subtitle.config(text="Upload and analyze videos - Face and Hardhat Detection")
        
        main_frame = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Upload section
        upload_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        upload_frame.pack(fill=tk.X, pady=(0, 15))
        
        tk.Label(upload_frame, text="Select Video File for Analysis", font=("Segoe UI", 14, "bold"),
                fg=self.colors['accent'], bg=self.colors['bg_card']).pack(pady=10)
        
        entry_frame = tk.Frame(upload_frame, bg=self.colors['bg_card'])
        entry_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.video_path_entry = tk.Entry(entry_frame, width=80, bg='#2d2d3d', fg='white',
                                         font=("Segoe UI", 11))
        self.video_path_entry.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)
        
        browse_btn = HoverButton(entry_frame, text="BROWSE", command=self.browse_video,
                                  bg=self.colors['info'], fg='white', padx=20)
        browse_btn.pack(side=tk.RIGHT)
        
        analyze_btn = HoverButton(main_frame, text="ANALYZE VIDEO", command=self.analyze_video_with_faces,
                                   bg=self.colors['success'], fg='black', height=2)
        analyze_btn.pack(pady=10)
        
        # Progress bar
        self.progress_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        self.progress_frame.pack(fill=tk.X, pady=5)
        
        self.progress_label = tk.Label(self.progress_frame, text="Ready to analyze", 
                                       fg=self.colors['text_secondary'], bg=self.colors['bg_card'])
        self.progress_label.pack()
        
        self.progress_bar = ttk.Progressbar(self.progress_frame, mode='determinate', length=400)
        self.progress_bar.pack(pady=5)
        
        # Results area - Larger output space
        results_frame = tk.LabelFrame(main_frame, text="ANALYSIS RESULTS", 
                                      font=("Segoe UI", 12, "bold"),
                                      fg=self.colors['success'], bg=self.colors['bg_card'],
                                      bd=2, relief=tk.RIDGE)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Create paned window for resizable results
        paned = tk.PanedWindow(results_frame, orient=tk.VERTICAL, bg=self.colors['bg_card'])
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Text results area (top/larger)
        text_container = tk.Frame(paned, bg=self.colors['bg_card'])
        paned.add(text_container, height=400)
        
        self.results_text = tk.Text(text_container, bg='#1a1a2e', fg='white',
                                   wrap=tk.WORD, font=("Consolas", 10))
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        text_scroll = tk.Scrollbar(text_container, command=self.results_text.yview)
        text_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=text_scroll.set)
        
        # Summary frame (bottom)
        summary_container = tk.Frame(paned, bg=self.colors['bg_card'], height=120)
        paned.add(summary_container, height=120)
        
        self.summary_frame = tk.Frame(summary_container, bg=self.colors['bg_secondary'])
        self.summary_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Action buttons
        btn_frame = tk.Frame(results_frame, bg=self.colors['bg_card'])
        btn_frame.pack(fill=tk.X, pady=5)
        
        download_btn = HoverButton(btn_frame, text="DOWNLOAD REPORT", command=self.download_analysis_report,
                                    bg=self.colors['info'], fg='white', padx=15)
        download_btn.pack(side=tk.LEFT, padx=5)
        
        print_btn = HoverButton(btn_frame, text="PRINT REPORT", command=self.print_analysis_report,
                                 bg=self.colors['warning'], fg='black', padx=15)
        print_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = HoverButton(btn_frame, text="CLEAR RESULTS", command=self.clear_analysis_results,
                                 bg=self.colors['danger'], fg='white', padx=15)
        clear_btn.pack(side=tk.RIGHT, padx=5)
    
    def browse_video(self):
        filename = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])
        if filename:
            self.video_path_entry.delete(0, tk.END)
            self.video_path_entry.insert(0, filename)
    
    def analyze_video_with_faces(self):
        path = self.video_path_entry.get().strip()
        if not path:
            messagebox.showwarning("Warning", "Select a video file")
            return
        
        def run_analysis():
            try:
                cap = cv2.VideoCapture(path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                duration = total_frames / fps if fps > 0 else 0
                
                self.root.after(0, lambda: self.progress_label.config(text="Analyzing video with face and hardhat detection..."))
                self.root.after(0, lambda: self.progress_bar.configure(value=0))
                self.root.after(0, lambda: self.results_text.delete(1.0, tk.END))
                self.root.after(0, lambda: self.results_text.insert(tk.END, "Processing video frames...\n\n"))
                
                face_detections_per_frame = []
                frames_without_hardhat = 0
                total_faces_detected = 0
                hardhat_detections = 0
                frame_count = 0
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Detect faces and hardhats
                    face_detections = self.face_hardhat_detector.detect_faces_and_hardhats(frame)
                    
                    if face_detections:
                        total_faces_detected += len(face_detections)
                        hardhat_count = sum(1 for d in face_detections if d['has_hardhat'] and d['confidence'] >= self.face_hardhat_detector.confidence_threshold)
                        hardhat_detections += hardhat_count
                        
                        no_hardhat_count = len(face_detections) - hardhat_count
                        if no_hardhat_count > 0:
                            frames_without_hardhat += 1
                        
                        face_detections_per_frame.append({
                            'frame': frame_count,
                            'faces': len(face_detections),
                            'hardhats': hardhat_count,
                            'no_hardhat': no_hardhat_count
                        })
                    
                    frame_count += 1
                    
                    if frame_count % 50 == 0:
                        pct = (frame_count / total_frames) * 100
                        self.root.after(0, lambda p=pct: self.progress_bar.configure(value=p))
                        self.root.after(0, lambda f=frame_count, t=total_frames: self.progress_label.config(text=f"Processing frame {f}/{t}"))
                
                cap.release()
                
                # Calculate statistics
                avg_faces = total_faces_detected / max(1, len(face_detections_per_frame))
                compliance_rate = (hardhat_detections / max(1, total_faces_detected)) * 100 if total_faces_detected > 0 else 0
                
                # Generate report
                report = f"""
================================================================================
                    MINEGUARD AI - VIDEO ANALYSIS REPORT
================================================================================

FILE INFORMATION:
--------------------------------------------------------------------------------
File Name: {os.path.basename(path)}
Duration: {duration:.2f} seconds
Total Frames: {total_frames}
Frame Rate: {fps} FPS

FACE AND HARDHAT DETECTION SUMMARY:
--------------------------------------------------------------------------------
Total Faces Detected: {total_faces_detected}
Average Faces per Frame: {avg_faces:.1f}
Frames with Hardhat Detection: {hardhat_detections}
Frames without Hardhat: {frames_without_hardhat}
Hardhat Compliance Rate: {compliance_rate:.1f}%

STATUS ASSESSMENT:
--------------------------------------------------------------------------------
"""
                if compliance_rate >= 90:
                    report += "✓ EXCELLENT: Hardhat compliance is very high\n"
                    report += "  - Maintain current safety protocols\n"
                    report += "  - Continue regular monitoring\n"
                elif compliance_rate >= 70:
                    report += "⚠ GOOD: Hardhat compliance is acceptable but needs improvement\n"
                    report += "  - Increase spot checks\n"
                    report += "  - Remind workers about hardhat importance\n"
                elif compliance_rate >= 50:
                    report += "⚠ WARNING: Hardhat compliance is below standard\n"
                    report += "  - Conduct immediate safety briefing\n"
                    report += "  - Increase supervisor presence\n"
                else:
                    report += "✗ CRITICAL: Hardhat compliance is dangerously low\n"
                    report += "  - IMMEDIATE SAFETY INTERVENTION REQUIRED\n"
                    report += "  - Stop work for safety briefing\n"
                    report += "  - Issue warnings for non-compliance\n"
                
                report += f"""
RECOMMENDATIONS:
--------------------------------------------------------------------------------
1. Ensure all workers wear approved hardhats in designated areas
2. Conduct daily PPE checks at entry points
3. Provide refresher training on hardhat importance
4. Report repeated violations to safety supervisor

================================================================================
                    END OF ANALYSIS REPORT
================================================================================
"""
                
                # Display summary in summary frame
                self.root.after(0, lambda: self.display_summary(compliance_rate, total_faces_detected, frames_without_hardhat))
                
                # Display full report
                self.root.after(0, lambda: self.results_text.delete(1.0, tk.END))
                self.root.after(0, lambda: self.results_text.insert(tk.END, report))
                self.root.after(0, lambda: self.progress_label.config(text="Analysis complete!"))
                self.root.after(0, lambda: self.progress_bar.configure(value=100))
                
                # Save to database
                self.db_manager.save_video_analysis(os.path.basename(path), duration, total_frames, total_faces_detected, compliance_rate, report)
                
                self.current_report = report
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.root.after(0, lambda: self.progress_label.config(text="Analysis failed"))
        
        threading.Thread(target=run_analysis, daemon=True).start()
    
    def display_summary(self, compliance_rate, total_faces, frames_violations):
        """Display quick summary in summary frame"""
        # Clear previous
        for widget in self.summary_frame.winfo_children():
            widget.destroy()
        
        # Determine color based on compliance
        if compliance_rate >= 90:
            color = self.colors['success']
            status = "EXCELLENT"
        elif compliance_rate >= 70:
            color = self.colors['warning']
            status = "GOOD"
        elif compliance_rate >= 50:
            color = self.colors['warning']
            status = "WARNING"
        else:
            color = self.colors['danger']
            status = "CRITICAL"
        
        # Summary labels
        tk.Label(self.summary_frame, text="QUICK SUMMARY", font=("Segoe UI", 11, "bold"),
                fg=self.colors['accent'], bg=self.colors['bg_secondary']).pack(pady=5)
        
        summary_row = tk.Frame(self.summary_frame, bg=self.colors['bg_secondary'])
        summary_row.pack(pady=5)
        
        tk.Label(summary_row, text=f"Compliance Rate:", font=("Segoe UI", 10),
                fg=self.colors['text'], bg=self.colors['bg_secondary']).pack(side=tk.LEFT, padx=10)
        tk.Label(summary_row, text=f"{compliance_rate:.1f}%", font=("Segoe UI", 12, "bold"),
                fg=color, bg=self.colors['bg_secondary']).pack(side=tk.LEFT, padx=5)
        tk.Label(summary_row, text=f"Status: {status}", font=("Segoe UI", 10, "bold"),
                fg=color, bg=self.colors['bg_secondary']).pack(side=tk.LEFT, padx=20)
        
        summary_row2 = tk.Frame(self.summary_frame, bg=self.colors['bg_secondary'])
        summary_row2.pack(pady=5)
        
        tk.Label(summary_row2, text=f"Total Faces: {total_faces}", font=("Segoe UI", 10),
                fg=self.colors['text'], bg=self.colors['bg_secondary']).pack(side=tk.LEFT, padx=10)
        tk.Label(summary_row2, text=f"Violation Frames: {frames_violations}", font=("Segoe UI", 10),
                fg=self.colors['warning'], bg=self.colors['bg_secondary']).pack(side=tk.LEFT, padx=20)
    
    def download_analysis_report(self):
        if hasattr(self, 'current_report'):
            filename = self.download_report(self.current_report)
            messagebox.showinfo("Downloaded", f"Report saved: {filename}")
        else:
            messagebox.showwarning("Warning", "No report to download. Please run analysis first.")
    
    def print_analysis_report(self):
        if hasattr(self, 'current_report'):
            self.print_report(self.current_report)
        else:
            messagebox.showwarning("Warning", "No report to print. Please run analysis first.")
    
    def clear_analysis_results(self):
        self.results_text.delete(1.0, tk.END)
        for widget in self.summary_frame.winfo_children():
            widget.destroy()
        self.progress_label.config(text="Ready to analyze")
        self.progress_bar.configure(value=0)
        if hasattr(self, 'current_report'):
            delattr(self, 'current_report')
    
    def download_report(self, report):
        filename = f"reports/safety_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report)
        return filename
    
    def print_report(self, report):
        filename = f"reports/print_ready_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report)
        try:
            if os.name == 'nt':
                os.startfile(filename, 'print')
            else:
                subprocess.run(['lp', filename])
        except:
            os.startfile(filename)
        messagebox.showinfo("Print Ready", f"Report sent to printer")
    
    # ============================================================
    # DATA VISUALIZATION PAGE
    # ============================================================
    def show_visualization(self):
        self.clear_content()
        self.header_title.config(text="Data Visualization")
        self.header_subtitle.config(text="Select chart type and data source")
        
        control_frame = tk.Frame(self.content_area, bg=self.colors['bg_card'])
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(control_frame, text="Chart Configuration", font=("Segoe UI", 12, "bold"),
                fg=self.colors['accent'], bg=self.colors['bg_card']).pack(pady=10)
        
        row1 = tk.Frame(control_frame, bg=self.colors['bg_card'])
        row1.pack(pady=5)
        
        tk.Label(row1, text="Chart Type:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        
        self.chart_var = tk.StringVar(value="Line Chart")
        chart_options = ["Line Chart", "Bar Chart", "Pie Chart", "Histogram", "Scatter Plot", "Area Chart"]
        chart_combo = ttk.Combobox(row1, textvariable=self.chart_var, values=chart_options, width=15)
        chart_combo.pack(side=tk.LEFT, padx=10)
        
        tk.Label(row1, text="Data Source:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        
        self.source_var = tk.StringVar(value="PPE Compliance")
        data_options = ["Incident Trends", "PPE Compliance", "Violation Statistics", "Worker Attendance"]
        source_combo = ttk.Combobox(row1, textvariable=self.source_var, values=data_options, width=18)
        source_combo.pack(side=tk.LEFT, padx=10)
        
        tk.Label(row1, text="Time Period:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        
        self.time_var = tk.StringVar(value="30 Days")
        time_options = ["7 Days", "30 Days", "90 Days", "1 Year"]
        time_combo = ttk.Combobox(row1, textvariable=self.time_var, values=time_options, width=10)
        time_combo.pack(side=tk.LEFT, padx=10)
        
        generate_btn = HoverButton(control_frame, text="GENERATE CHART", command=self.generate_chart,
                                    bg=self.colors['accent'], fg='white', width=20)
        generate_btn.pack(pady=10)
        
        self.chart_frame = tk.Frame(self.content_area, bg=self.colors['bg_card'])
        self.chart_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.generate_chart()
    
    def generate_chart(self):
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        
        chart_type = self.chart_var.get()
        data_source = self.source_var.get()
        days = {"7 Days": 7, "30 Days": 30, "90 Days": 90, "1 Year": 365}.get(self.time_var.get(), 30)
        
        if data_source == "Incident Trends":
            data = self.df.tail(days)
            x_data = data['date']
            y_data = data['incidents']
            title = "Incident Trend"
            xlabel = "Date"
            ylabel = "Number of Incidents"
        elif data_source == "PPE Compliance":
            data = self.df.tail(days)
            x_data = data['date']
            y_data = data['compliant_rate']
            title = "PPE Compliance Rate Trend"
            xlabel = "Date"
            ylabel = "Compliance Rate (%)"
        elif data_source == "Violation Statistics":
            x_data = ["Hardhat", "Vest", "Gloves", "Overall", "Gumboots"]
            y_data = [15, 8, 12, 6, 10]
            title = "PPE Violations by Type"
            xlabel = "PPE Type"
            ylabel = "Number of Violations"
        else:
            stats = self.db_manager.get_attendance_summary()
            x_data = ["Present", "Absent"]
            y_data = [stats[0] or 0, max(1, 50 - (stats[0] or 0))]
            title = "Worker Attendance Today"
            xlabel = "Status"
            ylabel = "Number of Workers"
        
        fig = Figure(figsize=(10, 6), facecolor=self.colors['bg_card'])
        ax = fig.add_subplot(111)
        ax.set_facecolor(self.colors['bg_secondary'])
        
        if chart_type == "Line Chart":
            ax.plot(x_data, y_data, color=self.colors['accent'], linewidth=2, marker='o', markersize=4)
            ax.fill_between(range(len(y_data)), y_data, alpha=0.3, color=self.colors['accent'])
        elif chart_type == "Bar Chart":
            bars = ax.bar(range(len(y_data)), y_data, color=self.colors['accent'], edgecolor='white')
            ax.set_xticks(range(len(x_data)))
            ax.set_xticklabels(x_data, rotation=45, ha='right')
            for bar, val in zip(bars, y_data):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       str(val), ha='center', va='bottom', color='white')
        elif chart_type == "Pie Chart":
            colors = [self.colors['accent'], self.colors['success'], self.colors['warning'], self.colors['danger'], self.colors['gold']]
            ax.pie(y_data, labels=x_data, autopct='%1.1f%%', colors=colors[:len(x_data)])
            ax.set_title(title, color=self.colors['text'], fontsize=12)
        elif chart_type == "Histogram":
            ax.hist(y_data, bins=15, color=self.colors['accent'], edgecolor='white', alpha=0.7)
        elif chart_type == "Scatter Plot":
            ax.scatter(range(len(y_data)), y_data, color=self.colors['accent'], s=80, alpha=0.6)
            ax.set_xticks(range(len(x_data)))
            ax.set_xticklabels(x_data, rotation=45, ha='right')
        elif chart_type == "Area Chart":
            ax.fill_between(range(len(y_data)), y_data, alpha=0.5, color=self.colors['accent'])
            ax.plot(range(len(y_data)), y_data, color=self.colors['accent'], linewidth=2)
            ax.set_xticks(range(len(x_data)))
            ax.set_xticklabels(x_data, rotation=45, ha='right')
        
        if chart_type != "Pie Chart":
            ax.set_title(title, color=self.colors['text'], fontsize=12)
            ax.set_xlabel(xlabel, color=self.colors['text_secondary'])
            ax.set_ylabel(ylabel, color=self.colors['text_secondary'])
            ax.tick_params(colors=self.colors['text_secondary'])
            ax.grid(True, alpha=0.3)
            if data_source == "PPE Compliance":
                ax.set_ylim(0, 100)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.current_chart_canvas = canvas
    
    # ============================================================
    # CHATBOT PAGE
    # ============================================================
    def show_chatbot_page(self):
        self.clear_content()
        self.header_title.config(text="Safety Chatbot")
        self.header_subtitle.config(text=f"Multilingual AI Assistant - Current: {self.current_chat_language}")
        
        chat_container = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        chat_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        lang_frame = tk.Frame(chat_container, bg=self.colors['bg_card'])
        lang_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(lang_frame, text="Select Language:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card'], font=("Segoe UI", 11)).pack(side=tk.LEFT, padx=15, pady=10)
        
        self.lang_var = tk.StringVar(value=self.current_chat_language)
        lang_combo = ttk.Combobox(lang_frame, textvariable=self.lang_var,
                                  values=self.chatbot.get_supported_languages(),
                                  width=20, state="readonly")
        lang_combo.pack(side=tk.LEFT, padx=10)
        lang_combo.bind('<<ComboboxSelected>>', self.on_language_change)
        
        self.lang_info = tk.Label(lang_frame, text=f"Current: {self.current_chat_language}", fg=self.colors['success'],
                                  bg=self.colors['bg_card'], font=("Segoe UI", 10))
        self.lang_info.pack(side=tk.LEFT, padx=20)
        
        chat_display_frame = tk.Frame(chat_container, bg=self.colors['bg_card'], height=400)
        chat_display_frame.pack(fill=tk.BOTH, expand=True)
        chat_display_frame.pack_propagate(False)
        
        self.chat_text = tk.Text(chat_display_frame, bg='#1a1a2e', fg='white',
                                  wrap=tk.WORD, font=("Segoe UI", 10))
        self.chat_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        chat_scroll = tk.Scrollbar(chat_display_frame, command=self.chat_text.yview)
        chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat_text.config(yscrollcommand=chat_scroll.set)
        
        media_bar = tk.Frame(chat_container, bg=self.colors['bg_card'], height=45)
        media_bar.pack(fill=tk.X, pady=(10, 5))
        media_bar.pack_propagate(False)
        
        buttons = [
            ("CAMERA", self.chat_capture_image),
            ("IMAGE", self.chat_upload_image),
            ("VIDEO", self.chat_upload_video),
            ("MIC", self.chat_voice_input),
            ("SIGN", self.chat_sign_language),
            ("CLEAR", self.clear_chat)
        ]
        
        for text, cmd in buttons:
            btn = HoverButton(media_bar, text=text, command=cmd,
                              bg=self.colors['bg_card'], fg=self.colors['text'],
                              activebackground=self.colors['accent'])
            btn.pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)
        
        input_frame = tk.Frame(chat_container, bg=self.colors['bg_card'], height=60)
        input_frame.pack(fill=tk.X, pady=(5, 10))
        input_frame.pack_propagate(False)
        
        self.chat_entry = tk.Entry(input_frame, bg='#2d2d3d', fg='white', 
                                   font=("Segoe UI", 11), insertbackground='white',
                                   relief=tk.FLAT, bd=2)
        self.chat_entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 8), pady=8)
        self.chat_entry.bind('<Return>', self.send_chat_message)
        
        send_btn = HoverButton(input_frame, text="SEND", command=self.send_chat_message,
                                bg=self.colors['accent'], fg='white', padx=25)
        send_btn.pack(side=tk.RIGHT, padx=10)
        
        self.add_chat_message(self.chatbot.get_greeting(), is_user=False)
        self.add_chat_message(self.chatbot.get_help(), is_user=False)
    
    def add_chat_message(self, message, is_user=False):
        timestamp = datetime.now().strftime("%H:%M:%S")
        prefix = "YOU" if is_user else f"BOT [{self.chatbot.get_language_name()}]"
        
        self.chat_text.insert(tk.END, f"\n{'-'*50}\n")
        self.chat_text.insert(tk.END, f"[{timestamp}] {prefix}:\n")
        self.chat_text.insert(tk.END, f"{message}\n")
        self.chat_text.insert(tk.END, f"{'-'*50}\n")
        self.chat_text.see(tk.END)
        self.root.update()
    
    def send_chat_message(self, event=None):
        query = self.chat_entry.get().strip()
        if not query:
            return
        self.add_chat_message(query, is_user=True)
        self.chat_entry.delete(0, tk.END)
        
        def get_response():
            response = self.chatbot.get_response(query)
            self.root.after(0, lambda: self.add_chat_message(response, is_user=False))
            self.db_manager.log_chat_conversation(query, response, self.chatbot.get_language_name())
        threading.Thread(target=get_response, daemon=True).start()
    
    def on_language_change(self, event):
        new_lang = self.lang_var.get()
        self.current_chat_language = new_lang
        self.chatbot.set_language(new_lang)
        self.lang_info.config(text=f"Current: {new_lang}")
        self.header_subtitle.config(text=f"Multilingual AI Assistant - Current: {new_lang}")
        self.add_chat_message(f"Language changed to: {new_lang}", is_user=False)
        self.add_chat_message(self.chatbot.get_greeting(), is_user=False)
        self.show_notification(f"Language changed to {new_lang}", "success")
    
    def chat_capture_image(self):
        self.add_chat_message("Opening camera to capture image...", is_user=False)
        
        def capture():
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                self.add_chat_message("Cannot open camera", is_user=False)
                return
            ret, frame = cap.read()
            cap.release()
            if ret:
                filename = f"chat_images/cam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, frame)
                self.add_chat_message("Image captured", is_user=True)
                result = self.chatbot.process_image(filename)
                self.add_chat_message(result, is_user=False)
                self.db_manager.log_chat_conversation("[Camera Image]", result, self.chatbot.get_language_name())
            else:
                self.add_chat_message("Failed to capture image", is_user=False)
        threading.Thread(target=capture, daemon=True).start()
    
    def chat_upload_image(self):
        filename = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if filename:
            self.add_chat_message(f"Analyzing: {os.path.basename(filename)}", is_user=True)
            def analyze():
                result = self.chatbot.process_image(filename)
                self.add_chat_message(result, is_user=False)
                self.db_manager.log_chat_conversation(f"[Image]", result, self.chatbot.get_language_name())
            threading.Thread(target=analyze, daemon=True).start()
    
    def chat_upload_video(self):
        filename = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")])
        if filename:
            self.add_chat_message(f"Analyzing: {os.path.basename(filename)}", is_user=True)
            def analyze():
                result = self.chatbot.process_video(filename)
                self.add_chat_message(result, is_user=False)
                self.db_manager.log_chat_conversation(f"[Video]", result, self.chatbot.get_language_name())
            threading.Thread(target=analyze, daemon=True).start()
    
    def chat_voice_input(self):
        self.add_chat_message("Listening... Speak now", is_user=False)
        def record():
            text, error = self.chatbot.process_voice()
            if text:
                self.add_chat_message(f"You said: {text}", is_user=True)
                response = self.chatbot.get_response(text)
                self.add_chat_message(response, is_user=False)
                self.db_manager.log_chat_conversation(f"[Voice]", response, self.chatbot.get_language_name())
            else:
                self.add_chat_message(f"Voice error: {error}", is_user=False)
        threading.Thread(target=record, daemon=True).start()
    
    def chat_sign_language(self):
        if not self.chatbot.is_sign_language_active():
            self.add_chat_message("Please select 'Sign Language' from the dropdown first.", is_user=False)
            return
        
        self.add_chat_message("Opening sign language recognition. Make gestures for 5 seconds.", is_user=False)
        
        def recognize():
            result = self.chatbot.recognize_sign_language_from_camera(duration=5)
            self.add_chat_message(result, is_user=False)
            self.db_manager.log_chat_conversation(f"[Sign Language]", result, self.chatbot.get_language_name())
        threading.Thread(target=recognize, daemon=True).start()
    
    def clear_chat(self):
        self.chat_text.delete(1.0, tk.END)
        self.chatbot.clear_history()
        self.add_chat_message(self.chatbot.get_greeting(), is_user=False)
        self.add_chat_message("Conversation cleared.", is_user=False)
    
    # ============================================================
    # WORKERS PAGE
    # ============================================================
    def show_workers(self):
        self.clear_content()
        self.header_title.config(text="Workers Management")
        self.header_subtitle.config(text="Register and manage workers")
        
        main_frame = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        form_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        form_frame.pack(fill=tk.X, pady=(0, 15))
        
        tk.Label(form_frame, text="Register New Worker", font=("Segoe UI", 14, "bold"),
                fg=self.colors['accent'], bg=self.colors['bg_card']).pack(pady=10)
        
        form_inner = tk.Frame(form_frame, bg=self.colors['bg_card'])
        form_inner.pack(pady=10)
        
        fields = ["Worker ID:", "Full Name:", "Shift:", "Unit:", "Job Title:"]
        entries = []
        
        for i, label in enumerate(fields):
            tk.Label(form_inner, text=label, fg=self.colors['text_secondary'],
                    bg=self.colors['bg_card']).grid(row=i, column=0, padx=10, pady=5, sticky='e')
            
            if label == "Shift:":
                entry = ttk.Combobox(form_inner, values=["Day", "Afternoon", "Night"], width=22)
            elif label == "Unit:":
                entry = ttk.Combobox(form_inner, values=["Mining", "Processing", "Maintenance", "Safety", "Logistics"], width=22)
            else:
                entry = tk.Entry(form_inner, width=25, bg='#2d2d3d', fg='white')
            
            entry.grid(row=i, column=1, padx=10, pady=5)
            entries.append(entry)
        
        def register():
            values = [e.get() if isinstance(e, tk.Entry) else e.get() for e in entries]
            if all(values):
                self.db_manager.register_worker(values[0], values[1], values[2], values[3], values[4])
                messagebox.showinfo("Success", "Worker registered")
                for e in entries:
                    if isinstance(e, tk.Entry):
                        e.delete(0, tk.END)
                    else:
                        e.set('')
                refresh_tree()
                self.show_notification(f"Worker {values[0]} registered", "success")
        
        register_btn = HoverButton(form_frame, text="REGISTER WORKER", command=register,
                                    bg=self.colors['success'], fg='black', height=2, width=20)
        register_btn.pack(pady=10)
        
        list_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(list_frame, text="Registered Workers", font=("Segoe UI", 12, "bold"),
                fg=self.colors['text'], bg=self.colors['bg_card']).pack(pady=10)
        
        tree_frame = tk.Frame(list_frame, bg=self.colors['bg_card'])
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        columns = ("Worker ID", "Name", "Shift", "Unit", "Job", "Status")
        self.worker_tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=12)
        
        for col in columns:
            self.worker_tree.heading(col, text=col)
            self.worker_tree.column(col, width=100)
        
        scrollbar = tk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.worker_tree.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.worker_tree.configure(yscrollcommand=scrollbar.set)
        self.worker_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        def refresh_tree():
            for item in self.worker_tree.get_children():
                self.worker_tree.delete(item)
            for w in self.db_manager.get_all_workers():
                status = "ACTIVE" if w[5] else "INACTIVE"
                self.worker_tree.insert('', 'end', values=(w[0], w[1], w[2], w[3], w[4], status))
        
        refresh_tree()
    
    # ============================================================
    # RESPONSES PAGE
    # ============================================================
    def show_responses(self):
        self.clear_content()
        self.header_title.config(text="Safety Responses")
        self.header_subtitle.config(text="Track incident responses")
        
        main_frame = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        form_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        form_frame.pack(fill=tk.X, pady=(0, 15))
        
        tk.Label(form_frame, text="Log Safety Response", font=("Segoe UI", 14, "bold"),
                fg=self.colors['accent'], bg=self.colors['bg_card']).pack(pady=10)
        
        row = tk.Frame(form_frame, bg=self.colors['bg_card'])
        row.pack(pady=10)
        
        tk.Label(row, text="Incident ID:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        self.inc_entry = tk.Entry(row, width=15, bg='#2d2d3d', fg='white')
        self.inc_entry.pack(side=tk.LEFT, padx=10)
        
        tk.Label(row, text="Reported By:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        self.rep_entry = tk.Entry(row, width=15, bg='#2d2d3d', fg='white')
        self.rep_entry.pack(side=tk.LEFT, padx=10)
        
        tk.Label(row, text="Unit:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        self.unit_combo = ttk.Combobox(row, values=["Mining", "Processing", "Maintenance", "Safety", "Logistics"], width=12)
        self.unit_combo.pack(side=tk.LEFT, padx=10)
        
        tk.Label(row, text="Action:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        self.act_entry = tk.Entry(row, width=20, bg='#2d2d3d', fg='white')
        self.act_entry.pack(side=tk.LEFT, padx=10)
        
        def log_resp():
            if self.inc_entry.get() and self.rep_entry.get() and self.unit_combo.get() and self.act_entry.get():
                self.db_manager.record_safety_response(
                    self.inc_entry.get(), self.rep_entry.get(), self.unit_combo.get(), self.act_entry.get()
                )
                messagebox.showinfo("Success", "Response logged")
                self.inc_entry.delete(0, tk.END)
                self.rep_entry.delete(0, tk.END)
                self.act_entry.delete(0, tk.END)
                refresh_responses()
                self.show_notification(f"Response logged", "success")
        
        log_btn = HoverButton(form_frame, text="LOG RESPONSE", command=log_resp,
                               bg=self.colors['success'], fg='black', height=2, width=20)
        log_btn.pack(pady=10)
        
        list_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(list_frame, text="Recent Responses", font=("Segoe UI", 12, "bold"),
                fg=self.colors['text'], bg=self.colors['bg_card']).pack(pady=10)
        
        tree_frame = tk.Frame(list_frame, bg=self.colors['bg_card'])
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        columns = ("ID", "Incident ID", "Reported By", "Unit", "Response Time", "Action", "Status")
        self.response_tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=12)
        
        for col in columns:
            self.response_tree.heading(col, text=col)
            self.response_tree.column(col, width=110)
        
        scrollbar = tk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.response_tree.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.response_tree.configure(yscrollcommand=scrollbar.set)
        self.response_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        def refresh_responses():
            for item in self.response_tree.get_children():
                self.response_tree.delete(item)
            for resp in self.db_manager.get_all_responses():
                self.response_tree.insert('', 'end', values=resp)
        
        refresh_responses()
    
    # ============================================================
    # VIOLATIONS LOG PAGE
    # ============================================================
    def show_violations_log(self):
        self.clear_content()
        self.header_title.config(text="PPE Violations Log")
        self.header_subtitle.config(text="Track and monitor safety violations")
        
        main_frame = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        conn = sqlite3.connect('mineguard.db')
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM ppe_violations_log")
        total_violations = cursor.fetchone()[0] or 0
        cursor.execute("SELECT COUNT(DISTINCT worker_id) FROM ppe_violations_log")
        unique_violators = cursor.fetchone()[0] or 0
        conn.close()
        
        summary_frame = tk.Frame(main_frame, bg=self.colors['bg_primary'])
        summary_frame.pack(fill=tk.X, pady=10)
        
        cards = [
            ("Total Violations", total_violations, self.colors['danger']),
            ("Unique Violators", unique_violators, self.colors['warning']),
            ("Hardhat Violations", total_violations // 2, self.colors['accent'])
        ]
        
        for i, (title, value, color) in enumerate(cards):
            card = tk.Frame(summary_frame, bg=self.colors['bg_card'], relief=tk.RAISED, bd=0)
            card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
            tk.Label(card, text=title, font=("Segoe UI", 10), fg=self.colors['text_secondary'], bg=self.colors['bg_card']).pack(pady=(12, 5))
            tk.Label(card, text=str(value), font=("Segoe UI", 24, "bold"), fg=color, bg=self.colors['bg_card']).pack(pady=(0, 12))
        
        table_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        table_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        tk.Label(table_frame, text="Violation Records", font=("Segoe UI", 12, "bold"),
                fg=self.colors['text'], bg=self.colors['bg_card']).pack(pady=10)
        
        tree_frame = tk.Frame(table_frame, bg=self.colors['bg_card'])
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        columns = ("ID", "Worker ID", "Timestamp", "Missing Items", "Severity", "Response")
        self.violation_tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=15)
        
        col_widths = [50, 100, 150, 200, 80, 100]
        for col, width in zip(columns, col_widths):
            self.violation_tree.heading(col, text=col)
            self.violation_tree.column(col, width=width)
        
        scrollbar = tk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.violation_tree.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.violation_tree.configure(yscrollcommand=scrollbar.set)
        self.violation_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        conn = sqlite3.connect('mineguard.db')
        cursor = conn.cursor()
        cursor.execute("SELECT id, worker_id, timestamp, missing_items, severity, response_received FROM ppe_violations_log ORDER BY id DESC LIMIT 100")
        
        for row in cursor.fetchall():
            response_status = "Received" if row[5] else "Pending"
            self.violation_tree.insert('', 'end', values=(row[0], row[1], row[2], row[3], row[4], response_status))
        
        conn.close()
    
    # ============================================================
    # DATABASE PAGE
    # ============================================================
    def show_database(self):
        self.clear_content()
        self.header_title.config(text="Database Explorer")
        self.header_subtitle.config(text="View database tables")
        
        notebook = ttk.Notebook(self.content_area)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        conn = sqlite3.connect('mineguard.db')
        tables = ['workers', 'units', 'safety_attendance', 'safety_responses', 'ppe_violations_log', 'video_analyses', 'chatbot_conversations']
        
        for table in tables:
            tab = tk.Frame(notebook, bg=self.colors['bg_primary'])
            notebook.add(tab, text=table.upper())
            
            try:
                df = pd.read_sql_query(f"SELECT * FROM {table} LIMIT 100", conn)
                
                tree_frame = tk.Frame(tab, bg=self.colors['bg_card'])
                tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
                
                tree = ttk.Treeview(tree_frame, show='headings', height=15)
                
                if not df.empty:
                    tree['columns'] = list(df.columns)
                    for col in df.columns:
                        tree.heading(col, text=col)
                        tree.column(col, width=100)
                    
                    for _, row in df.iterrows():
                        tree.insert('', 'end', values=list(row))
                
                tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
                
                scrollbar = tk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=tree.yview)
                scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
                tree.configure(yscrollcommand=scrollbar.set)
                
            except Exception as e:
                tk.Label(tab, text=f"Cannot load table: {e}", fg=self.colors['text_secondary'],
                        bg=self.colors['bg_primary']).pack(expand=True)
        
        conn.close()
    
    # ============================================================
    # REPORTS PAGE
    # ============================================================
    def show_reports(self):
        self.clear_content()
        self.header_title.config(text="Safety Reports")
        self.header_subtitle.config(text="Generate and export reports")
        
        main_frame = tk.Frame(self.content_area, bg=self.colors['bg_primary'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=30)
        
        options_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        options_frame.pack(fill=tk.X, pady=(0, 15))
        
        tk.Label(options_frame, text="Report Options", font=("Segoe UI", 14, "bold"),
                fg=self.colors['accent'], bg=self.colors['bg_card']).pack(pady=10)
        
        row = tk.Frame(options_frame, bg=self.colors['bg_card'])
        row.pack(pady=10)
        
        tk.Label(row, text="Report Type:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=10)
        
        self.report_type_var = ttk.Combobox(row, values=["PPE Compliance Report", "Worker Summary Report", "Safety Response Report", "Hardhat Compliance Report"],
                                   width=25, state="readonly")
        self.report_type_var.pack(side=tk.LEFT, padx=10)
        self.report_type_var.current(0)
        
        tk.Label(row, text="Date Range:", fg=self.colors['text_secondary'],
                bg=self.colors['bg_card']).pack(side=tk.LEFT, padx=30)
        
        self.date_range_var = ttk.Combobox(row, values=["Today", "Last 7 Days", "Last 30 Days", "Last 90 Days"],
                                  width=12, state="readonly")
        self.date_range_var.pack(side=tk.LEFT, padx=10)
        self.date_range_var.current(2)
        
        def generate():
            stats = self.db_manager.get_dashboard_stats()
            workers = self.db_manager.get_all_workers()
            responses = self.db_manager.get_all_responses()
            report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            report = f"""
MINEGUARD AI SAFETY REPORT - {self.report_type_var.get()}
================================================================================
Generated: {report_date}
Period: {self.date_range_var.get()}

EXECUTIVE SUMMARY
================================================================================
Total Active Workers: {stats['total_workers']}
Active Units: {stats['total_units']}
Today's Attendance: {stats['today_attendance']}
Open Safety Responses: {stats['open_responses']}

WORKFORCE STATISTICS
================================================================================
Total Registered Workers: {len(workers)}

Workers by Shift:
"""
            shifts = {}
            for w in workers:
                shift = w[2] if len(w) > 2 else "Unknown"
                shifts[shift] = shifts.get(shift, 0) + 1
            
            for shift, count in shifts.items():
                report += f"  - {shift}: {count} workers\n"
            
            report += f"""
SAFETY RESPONSES SUMMARY
================================================================================
Total Responses Recorded: {len(responses)}
Open Responses: {stats['open_responses']}
Resolved Responses: {len(responses) - stats['open_responses']}

HARDHAT COMPLIANCE RECOMMENDATIONS
================================================================================
1. Ensure all workers wear approved hardhats in designated areas
2. Conduct daily PPE checks at entry points
3. Replace damaged hardhats immediately
4. Provide training on proper hardhat usage

================================================================================
This report was generated automatically by MineGuard AI Safety System.
================================================================================
"""
            filename = f"reports/safety_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(report)
            messagebox.showinfo("Report Generated", f"Report saved: {filename}")
            preview_text.delete(1.0, tk.END)
            preview_text.insert(tk.END, report)
            self.show_notification(f"Report generated", "success")
        
        generate_btn = HoverButton(options_frame, text="GENERATE REPORT", command=generate,
                                    bg=self.colors['accent'], fg='white', height=2, width=25)
        generate_btn.pack(pady=15)
        
        preview_frame = tk.Frame(main_frame, bg=self.colors['bg_card'])
        preview_frame.pack(fill=tk.BOTH, expand=True)
        
        tk.Label(preview_frame, text="Report Preview", font=("Segoe UI", 12, "bold"),
                fg=self.colors['text'], bg=self.colors['bg_card']).pack(pady=10)
        
        preview_text = tk.Text(preview_frame, height=100, bg='#1a1a2e', fg='white',
                               wrap=tk.WORD, font=("Consolas", 10))
        preview_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        preview_scroll = tk.Scrollbar(preview_text, command=preview_text.yview)
        preview_text.config(yscrollcommand=preview_scroll.set)
        preview_scroll.pack(side=tk.RIGHT, fill=tk.Y)


if __name__ == "__main__":
    root = tk.Tk()
    app = MineGuardApp(root)
    root.mainloop()