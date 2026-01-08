import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import json
from datetime import datetime

class ASLDataCollector:
    def __init__(self, dataset_path='asl_dataset'):
        self.dataset_path = dataset_path
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7
        )
        
        # ASL alphabet (excluding J and Z which require motion)
        self.letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 
                       'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 
                       'S', 'T', 'U', 'V', 'W', 'X', 'Y']
        
        # Common words/phrases
        self.words = ['HELLO', 'THANK YOU', 'PLEASE', 'YES', 'NO', 'SORRY']
        
        # Create dataset structure
        self.create_dataset_structure()
    
    def create_dataset_structure(self):
        """Create organized dataset directory"""
        os.makedirs(self.dataset_path, exist_ok=True)
        
        # Create subdirectories
        os.makedirs(os.path.join(self.dataset_path, 'alphabet'), exist_ok=True)
        os.makedirs(os.path.join(self.dataset_path, 'words'), exist_ok=True)
        os.makedirs(os.path.join(self.dataset_path, 'metadata'), exist_ok=True)
        
        # Create CSV files
        self.csv_alphabet = os.path.join(self.dataset_path, 'metadata', 'alphabet_data.csv')
        self.csv_words = os.path.join(self.dataset_path, 'metadata', 'words_data.csv')
        
        # Initialize CSV with headers
        landmark_names = []
        for i in range(21):
            landmark_names.extend([f'x{i}', f'y{i}', f'z{i}'])
        
        headers = landmark_names + ['label', 'timestamp', 'user_id']
        
        # Write headers if files don't exist
        if not os.path.exists(self.csv_alphabet):
            with open(self.csv_alphabet, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
        
        if not os.path.exists(self.csv_words):
            with open(self.csv_words, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
    
    def save_to_csv(self, landmarks, label, is_word=False):
        """Save landmarks to CSV file"""
        csv_file = self.csv_words if is_word else self.csv_alphabet
        
        # Flatten landmarks
        flat_landmarks = []
        for lm in landmarks:
            flat_landmarks.extend([lm[0], lm[1], lm[2]])
        
        # Add metadata
        row = flat_landmarks + [
            label,
            datetime.now().isoformat(),
            'user_001'  # Change this per user
        ]
        
        # Append to CSV
        with open(csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
        
        # Also save as numpy file for redundancy
        np_path = os.path.join(
            self.dataset_path,
            'words' if is_word else 'alphabet',
            f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npy"
        )
        np.save(np_path, landmarks)
    
    def collect_letter(self, letter, num_samples=200):
        """Collect data for a specific letter"""
        cap = cv2.VideoCapture(0)
        
        samples_collected = 0
        recording = False
        
        print(f"\n📝 Collecting letter: {letter}")
        print(f"Hold the ASL sign for '{letter}'")
        print("-" * 40)
        
        while samples_collected < num_samples:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Extract landmarks
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.append([lm.x, lm.y, lm.z])
                    
                    if recording:
                        self.save_to_csv(landmarks, letter)
                        samples_collected += 1
                        
                        # Visual feedback
                        cv2.circle(frame, (50, 50), 20, (0, 255, 0), -1)
            
            # UI Display
            h, w = frame.shape[:2]
            
            # Progress bar
            progress = samples_collected / num_samples
            cv2.rectangle(frame, (0, h-10), (int(w * progress), h), (0, 200, 0), -1)
            
            # Text overlay
            cv2.putText(frame, f"Letter: {letter}", (20, 40),
                       cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2)
            cv2.putText(frame, f"Samples: {samples_collected}/{num_samples}", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            status = "RECORDING" if recording else "PAUSED"
            color = (0, 255, 0) if recording else (0, 0, 255)
            cv2.putText(frame, status, (w-200, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            cv2.imshow(f"Collect: {letter}", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):  # Space to toggle
                recording = not recording
                print(f"{'▶️ Recording' if recording else '⏸️ Paused'}")
        
        cap.release()
        cv2.destroyAllWindows()
        return samples_collected
    
    def collect_batch(self, num_samples_per_letter=200):
        """Collect data for all letters"""
        print("=" * 50)
        print("ASL DATA COLLECTION")
        print("=" * 50)
        
        total = 0
        for letter in self.letters[:5]:  # Start with first 5 letters
            collected = self.collect_letter(letter, num_samples_per_letter)
            total += collected
            
            if letter != self.letters[4]:  # Not the last one
                cont = input(f"\nContinue to next letter? (y/n): ")
                if cont.lower() != 'y':
                    break
        
        print(f"\n✅ Total samples collected: {total}")
        print(f"Dataset saved in: {self.dataset_path}/")

if __name__ == "__main__":
    collector = ASLDataCollector()
    collector.collect_batch(num_samples_per_letter=100)  # Start with 100 each
