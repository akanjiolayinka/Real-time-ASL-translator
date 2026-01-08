import cv2
import mediapipe as mp
import numpy as np

class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Track both hands
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
    def get_landmark_names(self):
        """Return names of all 21 landmarks"""
        return [
            'WRIST', 'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
            'INDEX_MCP', 'INDEX_PIP', 'INDEX_DIP', 'INDEX_TIP',
            'MIDDLE_MCP', 'MIDDLE_PIP', 'MIDDLE_DIP', 'MIDDLE_TIP',
            'RING_MCP', 'RING_PIP', 'RING_DIP', 'RING_TIP',
            'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP'
        ]
    
    def extract_landmarks(self, hand_landmarks, image_shape):
        """Extract normalized and pixel coordinates"""
        h, w, _ = image_shape
        
        landmarks_norm = []  # Normalized coordinates (0-1)
        landmarks_pixel = []  # Pixel coordinates
        
        for lm in hand_landmarks.landmark:
            landmarks_norm.append([lm.x, lm.y, lm.z])
            landmarks_pixel.append([int(lm.x * w), int(lm.y * h)])
        
        return np.array(landmarks_norm), np.array(landmarks_pixel)
    
    def calculate_finger_states(self, landmarks_norm):
        """Determine if each finger is extended"""
        # Finger tip landmarks indices
        tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        pip_ids = [2, 6, 10, 14, 18]  # PIP joints
        
        finger_states = []
        for tip_id, pip_id in zip(tip_ids, pip_ids):
            # Finger is extended if tip is higher than PIP (lower y value)
            is_extended = landmarks_norm[tip_id][1] < landmarks_norm[pip_id][1]
            finger_states.append(is_extended)
        
        return finger_states
    
    def run_tracker(self):
        """Main tracking loop"""
        cap = cv2.VideoCapture(0)
        
        print("Hand Tracking Active")
        print("Press 'q' to quit")
        print("Press 's' to save current landmarks")
        
        frame_count = 0
        while True:
            success, img = cap.read()
            if not success:
                continue
            
            img = cv2.flip(img, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.hands.process(img_rgb)
            
            hand_info = []
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    self.mp_draw.draw_landmarks(
                        img,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    # Extract and analyze
                    landmarks_norm, landmarks_pixel = self.extract_landmarks(
                        hand_landmarks, img.shape
                    )
                    
                    # Calculate finger states
                    finger_states = self.calculate_finger_states(landmarks_norm)
                    fingers = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
                    finger_text = ', '.join([
                        f"{fingers[i]}: {'UP' if state else 'DOWN'}" 
                        for i, state in enumerate(finger_states)
                    ])
                    
                    hand_info.append(finger_text)
            
            # Display info
            h, w = img.shape[:2]
            
            # Draw header
            cv2.rectangle(img, (0, 0), (w, 130), (40, 40, 40), -1)
            cv2.putText(img, "HAND TRACKING DEMO", (20, 40),
                       cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 2)
            cv2.putText(img, f"Frame: {frame_count}", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Display hand info
            if hand_info:
                for i, info in enumerate(hand_info):
                    cv2.putText(img, f"Hand {i+1}: {info}", 
                               (20, 110 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, (0, 255, 0), 1)
            
            # Instructions
            cv2.putText(img, "Q: Quit | S: Save landmarks", 
                       (w-300, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (255, 255, 0), 1)
            
            cv2.imshow("Hand Tracking", img)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                if results.multi_hand_landmarks:
                    print(f"\nSaved landmarks at frame {frame_count}")
                    np.save(f"landmarks_frame_{frame_count}.npy", landmarks_norm)
            
            frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    tracker = HandTracker()
    tracker.run_tracker()
