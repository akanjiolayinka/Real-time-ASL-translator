import os
import sys
import subprocess
import time

def run_phase(phase_number, script_name):
    """Run a specific phase"""
    print(f"\n{'='*60}")
    print(f"PHASE {phase_number}: {script_name.upper()}")
    print(f"{'='*60}")
    
    if os.path.exists(script_name):
        try:
            subprocess.run([sys.executable, script_name], check=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Error running {script_name}: {e}")
            return False
    else:
        print(f"❌ Script not found: {script_name}")
        return False

def main():
    print("\n🎯 ASL SIGN LANGUAGE TRANSLATOR - COMPLETE PROJECT")
    print("Follow these phases in order:\n")
    
    phases = [
        (1, "phase1_hand_tracking/hand_tracker.py", "Test hand tracking with MediaPipe"),
        (2, "phase2_data_collection/data_collector.py", "Collect ASL alphabet data"),
        (3, "phase3_model_training/train_classifiers.py", "Train machine learning models"),
        (4, "phase4_real_time/complete_translator.py", "Run real-time translation")
    ]
    
    current_phase = 1
    
    while True:
        print("\n📋 Available Phases:")
        for phase_num, script, description in phases:
            status = "✓" if phase_num < current_phase else " "
            print(f"  [{status}] Phase {phase_num}: {description}")
        
        print(f"\n  [ ] Phase 5: Advanced features")
        print(f"  [ ] Phase 6: Mobile deployment")
        
        choice = input(f"\nEnter phase number to run (1-4) or 'q' to quit: ")
        
        if choice.lower() == 'q':
            break
        
        try:
            phase_num = int(choice)
            if 1 <= phase_num <= 4:
                script_name = phases[phase_num-1][1]
                if run_phase(phase_num, script_name):
                    current_phase = max(current_phase, phase_num + 1)
            else:
                print("❌ Please enter a number between 1 and 4")
        except ValueError:
            print("❌ Invalid input")
    
    print("\n🎉 Project completed! Goodbye!")

if __name__ == "__main__":
    main()
