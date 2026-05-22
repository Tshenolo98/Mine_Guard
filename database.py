"""
Database Manager Module for MineGuard AI
"""

import sqlite3
from datetime import datetime, timedelta


class DatabaseManager:
    def __init__(self, db_path="mineguard.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS workers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                worker_id TEXT UNIQUE,
                full_name TEXT,
                shift TEXT,
                unit TEXT,
                job_title TEXT,
                is_active BOOLEAN DEFAULT 1,
                registration_date TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS units (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unit_name TEXT UNIQUE,
                unit_head TEXT,
                contact_number TEXT,
                shift_schedule TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS safety_attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                worker_id TEXT,
                check_in_time TEXT,
                check_out_time TEXT,
                ppe_status TEXT,
                safety_score REAL,
                shift TEXT,
                date TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS safety_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id TEXT,
                reported_by TEXT,
                unit_responded TEXT,
                response_time TEXT,
                action_taken TEXT,
                resolution_status TEXT,
                resolution_notes TEXT,
                resolved_at TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS ppe_violations_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                worker_id TEXT,
                timestamp TEXT,
                missing_items TEXT,
                severity TEXT,
                unit_notified TEXT,
                response_received BOOLEAN DEFAULT 0,
                confidence_score REAL
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS video_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                analysis_date TEXT,
                duration REAL,
                total_frames INTEGER,
                total_workers INTEGER,
                compliance_rate REAL,
                report TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chatbot_conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_query TEXT,
                bot_response TEXT,
                language TEXT,
                timestamp TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        
        self.init_default_units()
    
    def init_default_units(self):
        default_units = [
            ("Mining", "John Mkhize", "0821234567", "Day Shift"),
            ("Processing", "Sarah Ndlovu", "0821234568", "Rotating"),
            ("Maintenance", "Peter Molefe", "0821234569", "Night Shift"),
            ("Safety", "Thabo Dlamini", "0821234570", "All Shifts"),
            ("Logistics", "Mary Moyo", "0821234571", "Day Shift")
        ]
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        for unit in default_units:
            cursor.execute('INSERT OR IGNORE INTO units (unit_name, unit_head, contact_number, shift_schedule) VALUES (?, ?, ?, ?)', unit)
        conn.commit()
        conn.close()
    
    def register_worker(self, worker_id, full_name, shift, unit, job_title):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('INSERT OR REPLACE INTO workers (worker_id, full_name, shift, unit, job_title, registration_date, is_active) VALUES (?, ?, ?, ?, ?, ?, 1)', 
                      (worker_id, full_name, shift, unit, job_title, datetime.now().isoformat()))
        conn.commit()
        conn.close()
        return True
    
    def get_all_workers(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT worker_id, full_name, shift, unit, job_title, is_active FROM workers')
        results = cursor.fetchall()
        conn.close()
        return results
    
    def get_all_units(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT unit_name, unit_head, contact_number FROM units')
        results = cursor.fetchall()
        conn.close()
        return results
    
    def record_attendance(self, worker_id, ppe_status, safety_score, shift):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('INSERT INTO safety_attendance (worker_id, check_in_time, ppe_status, safety_score, shift, date) VALUES (?, ?, ?, ?, ?, ?)', 
                      (worker_id, datetime.now().isoformat(), ppe_status, safety_score, shift, datetime.now().strftime("%Y-%m-%d")))
        conn.commit()
        conn.close()
    
    def record_safety_response(self, incident_id, reported_by, unit_responded, action_taken):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('INSERT INTO safety_responses (incident_id, reported_by, unit_responded, response_time, action_taken, resolution_status) VALUES (?, ?, ?, ?, ?, ?)', 
                      (incident_id, reported_by, unit_responded, datetime.now().isoformat(), action_taken, 'IN_PROGRESS'))
        conn.commit()
        conn.close()
        return cursor.lastrowid
    
    def get_all_responses(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT id, incident_id, reported_by, unit_responded, response_time, action_taken, resolution_status FROM safety_responses ORDER BY response_time DESC')
        results = cursor.fetchall()
        conn.close()
        return results
    
    def log_chat_conversation(self, user_query, bot_response, language):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('INSERT INTO chatbot_conversations (user_query, bot_response, language, timestamp) VALUES (?, ?, ?, ?)', 
                      (user_query, bot_response, language, datetime.now().isoformat()))
        conn.commit()
        conn.close()
    
    def save_video_analysis(self, filename, duration, total_frames, total_workers, compliance_rate, report):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('INSERT INTO video_analyses (filename, analysis_date, duration, total_frames, total_workers, compliance_rate, report) VALUES (?, ?, ?, ?, ?, ?, ?)', 
                      (filename, datetime.now().isoformat(), duration, total_frames, total_workers, compliance_rate, report))
        conn.commit()
        conn.close()
    
    def get_dashboard_stats(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        total_workers = cursor.execute('SELECT COUNT(*) FROM workers WHERE is_active = 1').fetchone()[0]
        total_units = cursor.execute('SELECT COUNT(*) FROM units').fetchone()[0]
        today = datetime.now().strftime("%Y-%m-%d")
        today_attendance = cursor.execute('SELECT COUNT(*) FROM safety_attendance WHERE date = ?', (today,)).fetchone()[0]
        cursor.execute('SELECT COUNT(*) FROM safety_responses WHERE resolution_status = "IN_PROGRESS"')
        open_responses = cursor.fetchone()[0]
        conn.close()
        return {
            'total_workers': total_workers, 
            'total_units': total_units, 
            'today_attendance': today_attendance, 
            'open_responses': open_responses
        }
    
    def get_attendance_summary(self):
        today = datetime.now().strftime("%Y-%m-%d")
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        present = cursor.execute('SELECT COUNT(*) FROM safety_attendance WHERE date = ?', (today,)).fetchone()[0]
        conn.close()
        total_workers = len(self.get_all_workers())
        return (present, max(0, total_workers - present))


if __name__ == "__main__":
    db = DatabaseManager()
    print("Database initialized successfully")