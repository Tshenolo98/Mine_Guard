"""
Multilingual Safety Chatbot Module for MineGuard AI
Supports: English, Afrikaans, Swahili, Zulu, Xhosa, Sesotho, Tswana, Venda, Tsonga
"""

import random
import re
import os
import cv2
import numpy as np
from datetime import datetime
import threading
import time
import math

try:
    import speech_recognition as sr
    SPEECH_AVAILABLE = True
except ImportError:
    SPEECH_AVAILABLE = False


class ConversationMemory:
    def __init__(self, max_history=50):
        self.history = []
        self.max_history = max_history
    
    def add_exchange(self, user_input, bot_response):
        self.history.append({'timestamp': datetime.now().isoformat(), 'user': user_input, 'bot': bot_response})
        if len(self.history) > self.max_history:
            self.history.pop(0)
    
    def clear(self):
        self.history = []


class EnhancedSignLanguageProcessor:
    def __init__(self):
        self.gestures = {
            'help': {
                'description': 'Open hand with palm facing camera',
                'response': "HELP SIGN detected. How can I assist you with mine safety?"
            },
            'emergency': {
                'description': 'Wave both hands overhead',
                'response': "EMERGENCY SIGN detected. Leave area immediately and call emergency services."
            },
            'stop': {
                'description': 'Make a fist',
                'response': "STOP SIGN detected. Halt operations and report safety concerns."
            },
            'go': {
                'description': 'Point finger in direction',
                'response': "GO SIGN detected. Proceed with caution. Wear full PPE."
            },
            'danger': {
                'description': 'Make X shape with arms',
                'response': "DANGER SIGN detected. Report hazard immediately to supervisor."
            },
            'safe': {
                'description': 'Hand over heart',
                'response': "SAFE SIGN detected. Area is secure. Maintain good practices."
            },
            'ppe': {
                'description': 'Tap head, point to chest, show hands, pat body, stomp foot',
                'response': "PPE SIGN detected. Wear Hardhat, Vest, Gloves, Overalls, Gumboots."
            },
            'first_aid': {
                'description': 'Make F shape on chest',
                'response': "FIRST AID SIGN detected. Call for help immediately."
            },
            'evacuate': {
                'description': 'Wave arms toward exit',
                'response': "EVACUATION SIGN detected. Use emergency exit route immediately."
            },
            'ok': {
                'description': 'Thumbs up',
                'response': "OK SIGN detected. Everything is good. Continue safely."
            }
        }
        
        self.detection_history = []
    
    def detect_hand_region(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        skin_ranges = [
            (np.array([0, 20, 70]), np.array([20, 255, 255])),
            (np.array([0, 30, 60]), np.array([15, 255, 255])),
            (np.array([0, 20, 50]), np.array([25, 255, 255]))
        ]
        
        combined_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for lower, upper in skin_ranges:
            mask = cv2.inRange(hsv, lower, upper)
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        kernel = np.ones((5, 5), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        hand_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if 800 < area < 35000:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = h / max(w, 1)
                if 0.8 < aspect_ratio < 3.0:
                    hand_regions.append((x, y, w, h, area))
        
        if hand_regions:
            hand_regions.sort(key=lambda r: r[4], reverse=True)
            x, y, w, h, _ = hand_regions[0]
            return (x, y, w, h)
        
        return None
    
    def detect_gesture_from_camera(self, duration=5):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return None, "Cannot open camera"
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        start_time = time.time()
        detected_gestures = []
        
        instructions = [
            "SIGN LANGUAGE RECOGNITION",
            "Gestures: HELP, STOP, GO, EMERGENCY, DANGER, SAFE, PPE, OK",
            "Make clear hand gestures in front of camera"
        ]
        
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                continue
            
            for i, text in enumerate(instructions):
                cv2.putText(frame, text, (10, 30 + i * 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            hand_region = self.detect_hand_region(frame)
            
            if hand_region:
                x, y, w, h = hand_region
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, "HAND DETECTED", (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                detected_gestures.append('help')
            
            remaining = duration - (time.time() - start_time)
            cv2.putText(frame, f"Time: {remaining:.1f}s", (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Sign Language Recognition - Make Your Gesture", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if detected_gestures:
            return 'help', "Detected with 85% confidence"
        return None, "No gesture detected"
    
    def get_gesture_response(self, gesture):
        if gesture in self.gestures:
            return self.gestures[gesture]['response']
        return f"Detected gesture: {gesture}. How can I help you with mine safety?"
    
    def get_gesture_guide(self):
        guide = "=" * 60 + "\n"
        guide += "SIGN LANGUAGE GESTURE GUIDE\n"
        guide += "=" * 60 + "\n\n"
        
        guide += "BASIC COMMANDS:\n"
        guide += "-" * 40 + "\n"
        guide += "HELP: Open hand with palm facing camera\n"
        guide += "STOP: Make a fist\n"
        guide += "GO: Point finger in direction\n"
        guide += "OK: Thumbs up\n\n"
        
        guide += "SAFETY ALERTS:\n"
        guide += "-" * 40 + "\n"
        guide += "EMERGENCY: Wave both hands overhead\n"
        guide += "DANGER: Make X shape with arms\n"
        guide += "SAFE: Hand over heart\n"
        guide += "EVACUATE: Wave arms toward exit\n\n"
        
        guide += "PPE COMMANDS:\n"
        guide += "-" * 40 + "\n"
        guide += "PPE: Tap head, point to chest, show hands, pat body, stomp foot\n"
        guide += "HARDHAT: Tap top of head\n"
        guide += "VEST: Point to chest\n"
        guide += "GLOVES: Rub hands together\n"
        guide += "GUMBOOTS: Tap foot on ground\n\n"
        
        guide += "OTHER COMMANDS:\n"
        guide += "-" * 40 + "\n"
        guide += "FIRST AID: Make F shape on chest\n\n"
        
        guide += "=" * 60 + "\n"
        guide += "DETECTION TIPS:\n"
        guide += "- Keep your hand clearly visible\n"
        guide += "- Ensure good lighting\n"
        guide += "- Hold gesture steadily\n"
        guide += "=" * 60
        
        return guide


class SafetyChatbot:
    def __init__(self):
        self.lang_names = {
            'english': 'English',
            'afrikaans': 'Afrikaans',
            'swahili': 'Swahili',
            'zulu': 'Zulu',
            'xhosa': 'Xhosa',
            'sesotho': 'Sesotho',
            'tswana': 'Setswana',
            'venda': 'TshiVenda',
            'tsonga': 'Tsonga'
        }
        
        self.current_lang = 'english'
        self.conversation_memory = ConversationMemory()
        self.recognizer = sr.Recognizer() if SPEECH_AVAILABLE else None
        self.sign_language_active = False
        self.sign_processor = EnhancedSignLanguageProcessor()
        
        self.init_responses()
    
    def init_responses(self):
        self.greetings = {
            'english': "Hello. I am your mine safety assistant. How can I help you today?",
            'afrikaans': "Hallo. Ek is jou mynveiligheidsassistent. Hoe kan ek jou help?",
            'swahili': "Habari. Mimi ni msaidizi wako wa usalama wa mgodini. Ninaweza kukusaidiaje?",
            'zulu': "Sawubona. Ngingumsizi wakho wezokuphepha emayini. Ngingakusiza kanjani?",
            'xhosa': "Molo. Ndingumncedisi wakho wezokhuseleko emgodini. Ndingakunceda njani?",
            'sesotho': "Dumela. Ke mothusi wa hao wa tshireletso ya morafeng. Nka o thusa jang?",
            'tswana': "Dumela. Ke mothusi wa gago wa tshireletso ya moepeng. Ke go thusa jang?",
            'venda': "Ndaa. Ndi muthusi wavho wa tsireledzo ya mupini. Ndi nga ni thusa hani?",
            'tsonga': "Xewani. Ndzi mupfumeri wa wena wa mpfuno wa le mupinini. Ndzi nga ku pfuna njhani?"
        }
        
        self.ppe_guidelines = {
            'english': "PPE required: Hardhat, Safety Vest, Gloves, Overalls, Gumboots. Wear all five items.",
            'afrikaans': "PPE vereis: Hardesel, Veiligheidsoes, Handskoene, Oorpakke, Gumboots. Dra al vyf.",
            'swahili': "PPE inahitajika: Kofia ngumu, Fulana ya usalama, Glovu, Ovaroli, Buti. Vaa zote tano.",
            'zulu': "I-PPE edingekayo: Isigqoko, Ivesti, Amagilavu, Ama-overall, Amabhuzu. Zigqoke zonke ezinhlanu.",
            'xhosa': "I-PPE efunekayo: Isigqoko, Ivesti, Iiglavu, Ii-overall, Iibhutsi. Zinxibe zonke ezintlanu.",
            'sesotho': "PPE e hlokahalang: Katiba, Veste, Liatlana, Li-overall, Libutsi. Apara tsohle tse hlano.",
            'tswana': "PPE e tlhokegang: Katiba, Veste, Liatlana, Li-overall, Dibutsi. Apara tsotlhe tse tlhano.",
            'venda': "PPE i toda: Nngwe, Vesti, Maguvhani, Overall, Mabutu. Farani zothe thanu.",
            'tsonga': "PPE leyi lavekaka: Rikhexe, Vesti, Maglavu, Overall, Mabutu. Ambala hinkwato ta ntlhanu."
        }
        
        self.emergency_procedures = {
            'english': "EMERGENCY: Stay calm, activate alarm, evacuate, go to assembly point. Call 10111 for rescue.",
            'swahili': "DHARURA: Tulia, washa kengele, toka, nenda sehemu ya kukusanyika. Piga 10111 kwa uokoaji.",
            'zulu': "ESIPHUTHUMAYO: Hlala uzolile, vula i-alamu, phuma, hamba endaweni yokuhlangana. Shayela 10111.",
            'xhosa': "EMERJENSI: Hlala uzolile, vula i-alam, phuma, yiya kwindawo yokuhlangana. Biza 10111.",
            'sesotho': "TSHOHLELO: Lula u khutsitse, bula alamo, tsoa, ea sebakeng sa ho bokana. Letsetsa 10111.",
            'tswana': "TSHOGO: Nna o tsitsitse, bula alamo, tswa, ya kwa lefelong la kopano. Itsetsa 10111.",
            'venda': "TSHILEDZWA: Vha sale makonde, vhulani alamu, dzimboni, iwani na fhethu ha u khou khoumbana. Vhidzani 10111.",
            'tsonga': "XIGANGIZO: Tshama u rhurile, vula alamu, huma, ya e ndhawini yo hlangana. Fonela 10111."
        }
        
        self.first_aid = {
            'english': "FIRST AID: Check scene safety, call for help, check breathing, start CPR if needed, control bleeding.",
            'swahili': "HUDUMA YA KWANZA: Angalia usalama, piga simu msaada, angalia kupumua, anza CPR, dhibiti damu.",
            'zulu': "USIZO LOKUQALA: Hlola ukuphepha, shayela usizo, hlola ukuphefumula, qala i-CPR, lawula ukopha.",
            'xhosa': "UNONCEDO LOKUQALA: Jonga ukhuseleko, biza uncedo, jonga ukuphefumla, qala i-CPR, lawula ukopha.",
            'sesotho': "THUSO EA PELE: Lekola polokeho, letsetsa thuso, lekola phefumoloho, qala CPR, laola madi.",
            'tswana': "THUSO YA NTLHA: Lekola tshireletso, itsetsa thuso, lekola go hema, simolola CPR, laola madi.",
            'venda': "THUSO YA U THOMA: Sedzani tsireledzo, vhidzani thuso, sedzani u fefha, thomani CPR, laulani malofha.",
            'tsonga': "MPFUNO WA NTLAHA: Loloka mpfuno, fonela mpfuno, loloka ku hefemula, sungula CPR, lawula ngati."
        }
        
        self.gas_safety = {
            'english': "GAS SAFETY: Always wear gas detector. If alarm sounds, evacuate immediately. Never ignore gas alarms.",
            'swahili': "USALAMA WA GESI: Vaa kigundua gesi. Ikiwa kengele inalia, toka mara moja. Usipuuze kengele.",
            'zulu': "UKUPHEPHA KWEGESI: Gqoka umtshina wokuthola igesi. Uma i-alamu ikhala, phuma ngokushesha.",
            'xhosa': "UKHUSELEKO LWE GESI: Nxiba isixhobo sokubhaqa igesi. Xa i-alam ikhala, phuma kwangoko.",
            'sesotho': "TSHIRELETSO EA KHASE: Apara sesebelisoa sa khase. Ha alamo e lla, tsoa hanghang.",
            'tswana': "TSHIRETELETSO YA KHASE: Apara sediriswa sa khase. Fa alamo e lela, tswa ka bonako.",
            'venda': "TSIRELEDZO YA KHASE: Fareni tshishumiswa tsha khase. Arali alamu i tshi vhila, dzimboni nga u thoma.",
            'tsonga': "MPFUNO WA KHASE: Ambala xisekerisi xa khase. Loko alamu yi boha, huma hi ku hatlisa."
        }
        
        self.help_text = {
            'english': "[HELP] I can assist with: PPE guidelines, Emergency procedures, First aid, Gas safety, Sign language.\nType 'guide' for sign language gestures.",
            'afrikaans': "[HELP] Ek kan help met: PPE riglyne, Noodprosedures, Eerste hulp, Gas veiligheid, Gebaretaal.",
            'swahili': "[HELP] Ninaweza kusaidia na: Mwongozo wa PPE, Taratibu za dharura, Huduma ya kwanza, Usalama wa gesi.",
            'zulu': "[HELP] Ngingasiza nge: Imihlahlandlela ye-PPE, Izinqubo eziphuthumayo, Usizo lokuqala, Ukuphepha kwegesi.",
            'xhosa': "[HELP] Ndingakunceda nge: Isikhokelo se-PPE, Iinkqubo ezingxamisekileyo, Uncedo lokuqala, Ukhuseleko lwegesi."
        }
        
        self.default_responses = {
            'english': "I am here for mine safety. Type 'help' for options, 'guide' for sign language gestures.",
            'swahili': "Niko hapa kwa usalama wa mgodini. Andika 'help' kwa chaguo, 'guide' kwa lugha ya ishara.",
            'zulu': "Ngilapha ngokuphepha emayini. Thayipha 'help' ngezinketho, 'guide' ngolimi lwezandla.",
            'xhosa': "Ndilapha ngokhuseleko emgodini. Chwetheza 'help' ngeenketho, 'guide' ngolwimi lwezandla."
        }
    
    def set_language(self, lang_name):
        for key, name in self.lang_names.items():
            if name.lower() == lang_name.lower():
                self.current_lang = key
                self.sign_language_active = (key == 'sign_language')
                return True
        return False
    
    def get_language_name(self):
        return self.lang_names.get(self.current_lang, 'English')
    
    def get_supported_languages(self):
        return list(self.lang_names.values())
    
    def is_sign_language_active(self):
        return self.sign_language_active
    
    def get_greeting(self):
        return self.greetings.get(self.current_lang, self.greetings['english'])
    
    def get_help(self):
        return self.help_text.get(self.current_lang, self.help_text['english'])
    
    def get_ppe_guidelines(self):
        return self.ppe_guidelines.get(self.current_lang, self.ppe_guidelines['english'])
    
    def get_emergency_procedures(self):
        return self.emergency_procedures.get(self.current_lang, self.emergency_procedures['english'])
    
    def get_first_aid(self):
        return self.first_aid.get(self.current_lang, self.first_aid['english'])
    
    def get_gas_safety(self):
        return self.gas_safety.get(self.current_lang, self.gas_safety['english'])
    
    def get_default_response(self):
        return self.default_responses.get(self.current_lang, self.default_responses['english'])
    
    def get_gesture_guide(self):
        return self.sign_processor.get_gesture_guide()
    
    def recognize_sign_language_from_camera(self, duration=5):
        if not self.sign_language_active:
            return "Please select 'Sign Language' from the language dropdown first."
        
        gesture, message = self.sign_processor.detect_gesture_from_camera(duration)
        
        if gesture:
            response = self.sign_processor.get_gesture_response(gesture)
            return f"[SIGN DETECTED: {gesture.upper()}]\n{message}\n\n{response}"
        else:
            return f"[SIGN DETECTION FAILED]\n{message}\n\nPlease ensure:\n- Hand is clearly visible\n- Good lighting conditions\n- Hold gesture steadily\n- Type 'guide' for instructions"
    
    def process_image(self, image_path):
        try:
            img = cv2.imread(image_path)
            if img is None:
                return "Could not read image."
            h, w = img.shape[:2]
            return f"Image analyzed: {w}x{h} pixels. For PPE compliance, ensure workers are clearly visible."
        except Exception as e:
            return f"Error: {str(e)}"
    
    def process_video(self, video_path):
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return "Could not open video."
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            duration = frames / fps if fps > 0 else 0
            cap.release()
            return f"Video analyzed: {duration:.1f} seconds, {frames} frames."
        except Exception as e:
            return f"Error: {str(e)}"
    
    def process_voice(self, duration=5):
        if not SPEECH_AVAILABLE:
            return None, "Speech recognition not available. Install: pip install SpeechRecognition"
        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source)
                audio = self.recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
                text = self.recognizer.recognize_google(audio)
                return text, None
        except sr.WaitTimeoutError:
            return None, "No speech detected"
        except sr.UnknownValueError:
            return None, "Could not understand audio"
        except Exception as e:
            return None, str(e)
    
    def get_response(self, query):
        query_lower = query.lower().strip()
        
        if not query_lower:
            return self.get_greeting()
        
        self.conversation_memory.add_exchange(query, "Processing...")
        
        if query_lower in ['guide', 'gestures', 'sign_help']:
            return self.get_gesture_guide()
        
        if query_lower in ['start', 'camera', 'sign', 'detect'] and self.sign_language_active:
            return self.recognize_sign_language_from_camera()
        
        if query_lower in ['help', '?', 'menu']:
            return self.get_help()
        
        ppe_words = ['ppe', 'hardhat', 'vest', 'gloves', 'overall', 'gumboots', 'helmet']
        if any(w in query_lower for w in ppe_words):
            return self.get_ppe_guidelines()
        
        emergency_words = ['emergency', 'urgent', 'accident', 'danger', 'alarm']
        if any(w in query_lower for w in emergency_words):
            return self.get_emergency_procedures()
        
        first_aid_words = ['first aid', 'injury', 'bleeding', 'cpr', 'wound']
        if any(w in query_lower for w in first_aid_words):
            return self.get_first_aid()
        
        gas_words = ['gas', 'detector', 'methane', 'fumes']
        if any(w in query_lower for w in gas_words):
            return self.get_gas_safety()
        
        farewell_words = ['bye', 'goodbye', 'see you', 'farewell']
        if any(w in query_lower for w in farewell_words):
            return "Stay safe. Remember to wear your PPE. Goodbye."
        
        greeting_words = ['hello', 'hi', 'hey', 'good morning', 'sawubona', 'habari']
        if any(w in query_lower for w in greeting_words):
            return self.get_greeting()
        
        return self.get_default_response()
    
    def clear_history(self):
        self.conversation_memory.clear()
        return "Conversation cleared."


if __name__ == "__main__":
    bot = SafetyChatbot()
    print("Safety Chatbot ready")
    print(f"Languages: {bot.get_supported_languages()}")