import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
from collections import deque, defaultdict
import tensorflow as tf
from tensorflow import keras
import json

class ASLRealTimeTranslator:
    def __init__(self):
        # Load models
        self.load_models()
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.5
        )
        
        # Visualization
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Prediction history for smoothing
        self.history = deque(maxlen=30)
        self.word_history = deque(maxlen=60)
        
        # Sentence building
        self.sentence = []
        self.last_added = None
        self.confidence_threshold = 0.85
        
        # Performance tracking
        self.fps_history = deque(maxlen=30)
        self.prev_time = time.time()
        
        # Color scheme
        self.colors = {
            'high_confidence': (0, 255, 0),
            'medium_confidence': (0, 255, 255),
            'low_confidence': (0, 165, 255),
            'no_hand': (0, 0, 255),
            'text': (255, 255, 255),
            'background': (40, 40, 40)
        }
    
    def load_models(self):
        """Load all trained models"""
        print("Loading models...")
        
        try:
            # Load traditional model
            with open('models/alphabet_model.pkl', 'rb') as f:
                self.rf_model = pickle.load(f)
            
            # Load CNN model
            self.cnn_model = keras.models.load_model('models/cnn_alphabet_model.h5')
            
            # Load scalers and encoders
            with open('models/scalers.pkl', 'rb') as f:
                self.scalers = pickle.load(f)
            
            with open('models/label_encoders.pkl', 'rb') as f:
                self.label_encoders = pickle.load(f)
            
            print(f"✅ Models loaded successfully!")
            print(f"   Classes: {self.label_encoders['alphabet'].classes_}")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            print("Please train models first!")
            exit()
    
    def preprocess_landmarks(self, landmarks):
        """Preprocess landmarks for model input"""
        # Flatten landmarks
        flat = []
        for lm in landmarks:
            flat.extend([lm.x, lm.y, lm.z])
        
        return np.array(flat)
    
    def predict_with_ensemble(self, landmarks_flat):
        """Use ensemble of models for prediction"""
        predictions = []
        confidences = []
        
        # 1. Random Forest prediction
        X_scaled = self.scalers['alphabet'].transform([landmarks_flat])
        rf_proba = self.rf_model.predict_proba(X_scaled)[0]
        rf_pred = self.rf_model.predict(X_scaled)[0]
        rf_conf = rf_proba.max()
        
        predictions.append(rf_pred)
        confidences.append(rf_conf)
        
        # 2. CNN prediction
        X_cnn = landmarks_flat.reshape(1, -1, 3)
        cnn_proba = self.cnn_model.predict(X_cnn, verbose=0)[0]
        cnn_pred = np.argmax(cnn_proba)
        cnn_conf = cnn_proba.max()
        
        predictions.append(cnn_pred)
        confidences.append(cnn_conf)
        
        # Ensemble: weighted average
        if rf_conf > 0.8 and cnn_conf > 0.8:
            # Both confident - use RF (usually more stable)
            final_pred = rf_pred
            final_conf = (rf_conf + cnn_conf) / 2
        else:
            # Use the more confident model
            if rf_conf >= cnn_conf:
                final_pred = rf_pred
                final_conf = rf_conf
            else:
                final_pred = cnn_pred
                final_conf = cnn_conf
        
        # Decode prediction
        letter = self.label_encoders['alphabet'].inverse_transform([final_pred])[0]
        
        return letter, final_conf
    
    def smooth_prediction(self, current_letter, confidence):
        """Apply temporal smoothing to predictions"""
        self.history.append((current_letter, confidence))
        
        if len(self.history) == self.history.maxlen:
            # Count occurrences
            letter_counts = defaultdict(float)
            for letter, conf in self.history:
                letter_counts[letter] += conf  # Weight by confidence
            
            # Find most common weighted letter
            if letter_counts:
                best_letter = max(letter_counts, key=letter_counts.get)
                avg_confidence = letter_counts[best_letter] / sum(
                    1 for l, _ in self.history if l == best_letter
                )
                
                # Only update if stable
                if avg_confidence > self.confidence_threshold:
                    return best_letter, avg_confidence
        
        return current_letter, confidence
    
    def build_word(self, letter, confidence):
        """Build words from individual letters"""
        current_time = time.time()
        
        if self.last_added and (current_time - self.last_added) > 2.0:
            # Add space after pause
            self.sentence.append(' ')
            self.word_history.clear()
        
        self.word_history.append(letter)
        
        # Check if we should add to sentence
        if len(self.word_history) >= 10:
            # Get most common letter in recent history
            counts = defaultdict(int)
            for l in self.word_history:
                counts[l] += 1
            
            most_common = max(counts, key=counts.get)
            frequency = counts[most_common] / len(self.word_history)
            
            if frequency > 0.7 and confidence > 0.85:
                if not self.sentence or self.sentence[-1] != most_common:
                    self.sentence.append(most_common)
                    self.last_added = current_time
                    return True
        
        return False
    
    def draw_interface(self, frame, letter, confidence, hand_detected):
        """Draw the complete user interface"""
        h, w = frame.shape[:2]
        
        # ===== TOP PANEL =====
        top_panel = np.zeros((180, w, 3), dtype=np.uint8)
        top_panel[:] = self.colors['background']
        
        # Title
        cv2.putText(top_panel, "ASL REAL-TIME TRANSLATOR", (20, 50),
                   cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 255, 255), 2)
        
        # Current prediction
        if hand_detected and letter:
            # Color based on confidence
            if confidence > 0.9:
                color = self.colors['high_confidence']
            elif confidence > 0.7:
                color = self.colors['medium_confidence']
            else:
                color = self.colors['low_confidence']
            
            prediction_text = f"{letter} ({confidence:.1%})"
            cv2.putText(top_panel, prediction_text, (20, 100),
                       cv2.FONT_HERSHEY_DUPLEX, 1.8, color, 3)
            
            # Confidence bar
            bar_width = int(w * confidence)
            cv2.rectangle(top_panel, (0, 130), (bar_width, 150), color, -1)
            cv2.putText(top_panel, "Confidence", (10, 145),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            cv2.putText(top_panel, "Show hand to camera", (20, 100),
                       cv2.FONT_HERSHEY_DUPLEX, 1.2, self.colors['no_hand'], 2)
        
        # FPS
        fps = np.mean(self.fps_history) if self.fps_history else 0
        fps_color = self.colors['high_confidence'] if fps > 20 else self.colors['low_confidence']
        cv2.putText(top_panel, f"FPS: {int(fps)}", (w - 120, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, fps_color, 2)
        
        # ===== SENTENCE PANEL =====
        sentence_panel = np.zeros((100, w, 3), dtype=np.uint8)
        sentence_panel[:] = (30, 30, 50)
        
        # Current sentence
        sentence_text = ''.join(self.sentence[-50:])  # Last 50 characters
        cv2.putText(sentence_panel, "Sentence:", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(sentence_panel, sentence_text, (20, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Word count
        word_count = len(''.join(self.sentence).split())
        cv2.putText(sentence_panel, f"Words: {word_count}", (w - 150, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 255), 1)
        
        # ===== INFO PANEL =====
        info_panel = np.zeros((60, w, 3), dtype=np.uint8)
        
        # Instructions
        instructions = [
            "Q: Quit",
            "C: Clear Sentence",
            "S: Save Sentence",
            "R: Reset All"
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(info_panel, instruction, 
                       (20 + i*200, 35), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 255, 0), 1)
        
        # Mode indicator
        cv2.putText(info_panel, "Mode: Alphabet Translation", 
                   (w - 300, 35), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 255), 1)
        
        # ===== COMBINE PANELS =====
        combined_ui = np.vstack([top_panel, sentence_panel, info_panel])
        frame_with_ui = np.vstack([combined_ui, frame])
        
        return frame_with_ui
    
    def run(self):
        """Main translation loop"""
        cap = cv2.VideoCapture(0)
        
        print("\n" + "=" * 50)
        print("ASL REAL-TIME TRANSLATOR")
        print("=" * 50)
        print("\nCommands:")
        print("  Q - Quit")
        print("  C - Clear sentence")
        print("  S - Save sentence to file")
        print("  R - Reset everything")
        print("\nHold each sign steady for 2 seconds to add to sentence")
        print("-" * 50)
        
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            # Flip and process
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            current_letter = ""
            confidence = 0
            hand_detected = False
            
            if results.multi_hand_landmarks:
                hand_detected = True
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    self.mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    # Extract landmarks
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.append(lm)
                    
                    # Predict
                    landmarks_flat = self.preprocess_landmarks(landmarks)
                    letter, conf = self.predict_with_ensemble(landmarks_flat)
                    
                    # Smooth prediction
                    current_letter, confidence = self.smooth_prediction(letter, conf)
                    
                    # Build sentence
                    if confidence > self.confidence_threshold:
                        self.build_word(current_letter, confidence)
            
            # Calculate FPS
            current_time = time.time()
            fps = 1 / (current_time - self.prev_time) if self.prev_time else 0
            self.prev_time = current_time
            self.fps_history.append(fps)
            
            # Draw interface
            frame = self.draw_interface(frame, current_letter, confidence, hand_detected)
            
            # Display
            cv2.imshow('ASL Real-Time Translator', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.sentence = []
                print("📝 Sentence cleared")
            elif key == ord('s'):
                if self.sentence:
                    sentence_text = ''.join(self.sentence)
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"sentence_{timestamp}.txt"
                    
                    with open(filename, 'w') as f:
                        f.write(sentence_text)
                    
                    print(f"💾 Sentence saved to {filename}")
            elif key == ord('r'):
                self.sentence = []
                self.history.clear()
                self.word_history.clear()
                print("🔄 All data reset")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final summary
        print("\n" + "=" * 50)
        print("SESSION SUMMARY")
        print("=" * 50)
        if self.sentence:
            final_sentence = ''.join(self.sentence)
            print(f"Final Sentence: {final_sentence}")
            print(f"Length: {len(final_sentence)} characters")
        print(f"Average FPS: {np.mean(self.fps_history):.1f}")
        print("Thank you for using ASL Translator!")
        print("=" * 50)

if __name__ == "__main__":
    translator = ASLRealTimeTranslator()
    translator.run()
