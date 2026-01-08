import numpy as np
import pandas as pd
import os
import pickle
import json
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers, models

class ASLClassifier:
    def __init__(self, dataset_path='asl_dataset'):
        self.dataset_path = dataset_path
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        
    def load_data(self, data_type='alphabet'):
        """Load data from CSV files"""
        csv_file = os.path.join(self.dataset_path, 'metadata', f'{data_type}_data.csv')
        
        if not os.path.exists(csv_file):
            print(f"❌ Data file not found: {csv_file}")
            return None, None
        
        df = pd.read_csv(csv_file)
        
        # Separate features and labels
        landmark_cols = [col for col in df.columns if col.startswith(('x', 'y', 'z'))]
        X = df[landmark_cols].values
        y = df['label'].values
        
        print(f"✅ Loaded {len(X)} samples for {data_type}")
        print(f"   Features: {X.shape}")
        print(f"   Classes: {np.unique(y)}")
        
        return X, y
    
    def create_features(self, X):
        """Create additional features from landmarks"""
        n_samples = X.shape[0]
        n_features = []
        
        for i in range(n_samples):
            landmarks = X[i].reshape(-1, 3)  # Reshape to (21, 3)
            
            # Calculate distances between key points
            features = []
            
            # Finger lengths
            finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
            finger_mcps = [2, 5, 9, 13, 17]   # Corresponding MCP joints
            
            for tip, mcp in zip(finger_tips, finger_mcps):
                length = np.linalg.norm(landmarks[tip] - landmarks[mcp])
                features.append(length)
            
            # Angles between fingers
            # Angle between index and middle finger
            v1 = landmarks[8] - landmarks[5]  # Index finger vector
            v2 = landmarks[12] - landmarks[9] # Middle finger vector
            angle = np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
            features.append(angle)
            
            # Hand openness (distance from centroid to fingertips)
            centroid = np.mean(landmarks, axis=0)
            avg_tip_distance = np.mean([
                np.linalg.norm(landmarks[i] - centroid) 
                for i in finger_tips
            ])
            features.append(avg_tip_distance)
            
            n_features.append(features)
        
        return np.array(n_features)
    
    def train_traditional_classifiers(self, X, y, data_type='alphabet'):
        """Train multiple traditional ML classifiers"""
        print(f"\n🤖 Training Traditional Classifiers for {data_type}")
        print("-" * 40)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers[data_type] = scaler
        
        # Encode labels
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train)
        y_test_encoded = le.transform(y_test)
        self.label_encoders[data_type] = le
        
        # Define classifiers
        classifiers = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=42,
                class_weight='balanced'
            ),
            'SVM': SVC(
                C=10,
                kernel='rbf',
                gamma='scale',
                probability=True,
                random_state=42
            ),
            'KNN': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                metric='euclidean'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        }
        
        results = {}
        
        for name, clf in classifiers.items():
            print(f"\nTraining {name}...")
            
            # Train
            clf.fit(X_train_scaled, y_train_encoded)
            
            # Evaluate
            train_score = clf.score(X_train_scaled, y_train_encoded)
            test_score = clf.score(X_test_scaled, y_test_encoded)
            
            # Cross-validation
            cv_scores = cross_val_score(clf, X_train_scaled, y_train_encoded, cv=5)
            
            results[name] = {
                'classifier': clf,
                'train_score': train_score,
                'test_score': test_score,
                'cv_mean': np.mean(cv_scores),
                'cv_std': np.std(cv_scores)
            }
            
            print(f"  Train Accuracy: {train_score:.3f}")
            print(f"  Test Accuracy: {test_score:.3f}")
            print(f"  CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
            
            # Save best model
            if name == 'Random Forest':  # Usually performs best
                self.models[data_type] = clf
        
        return results
    
    def train_cnn_model(self, X, y, data_type='alphabet'):
        """Train a CNN model for landmark sequences"""
        print(f"\n🧠 Training CNN Model for {data_type}")
        print("-" * 40)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Reshape for CNN (samples, timesteps, features)
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1] // 3, 3)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1] // 3, 3)
        
        print(f"Reshaped X_train: {X_train.shape}")
        print(f"Reshaped X_test: {X_test.shape}")
        
        # Encode labels
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train)
        y_test_encoded = le.transform(y_test)
        self.label_encoders[f'cnn_{data_type}'] = le
        
        # Build CNN model
        model = models.Sequential([
            layers.Input(shape=(X_train.shape[1], 3)),
            
            # Spatial convolution layers
            layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            layers.Conv1D(256, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            # Global features
            layers.GlobalAveragePooling1D(),
            
            # Dense layers
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(len(le.classes_), activation='softmax')
        ])
        
        # Compile
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001
            )
        ]
        
        # Train
        history = model.fit(
            X_train, y_train_encoded,
            validation_data=(X_test, y_test_encoded),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        test_loss, test_acc = model.evaluate(X_test, y_test_encoded, verbose=0)
        print(f"\n✅ CNN Results:")
        print(f"   Test Accuracy: {test_acc:.3f}")
        print(f"   Test Loss: {test_loss:.4f}")
        
        # Save model
        self.models[f'cnn_{data_type}'] = model
        
        return history, model
    
    def visualize_results(self, results, history=None):
        """Visualize training results"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Classifier Comparison
        if results:
            classifiers = list(results.keys())
            test_scores = [results[clf]['test_score'] for clf in classifiers]
            cv_scores = [results[clf]['cv_mean'] for clf in classifiers]
            
            x = np.arange(len(classifiers))
            width = 0.35
            
            axes[0, 0].bar(x - width/2, test_scores, width, label='Test Score')
            axes[0, 0].bar(x + width/2, cv_scores, width, label='CV Score')
            axes[0, 0].set_xlabel('Classifier')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].set_title('Classifier Performance Comparison')
            axes[0, 0].set_xticks(x)
            axes[0, 0].set_xticklabels(classifiers, rotation=45)
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # 2. CNN Training History
        if history:
            axes[0, 1].plot(history.history['accuracy'], label='Train')
            axes[0, 1].plot(history.history['val_accuracy'], label='Validation')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].set_title('CNN Training History')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            axes[1, 0].plot(history.history['loss'], label='Train')
            axes[1, 0].plot(history.history['val_loss'], label='Validation')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title('CNN Loss History')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # 3. Feature Importance (Random Forest)
        if 'alphabet' in self.models:
            rf_model = self.models.get('alphabet')
            if rf_model and hasattr(rf_model, 'feature_importances_'):
                importances = rf_model.feature_importances_
                indices = np.argsort(importances)[-20:]  # Top 20 features
                
                # Get feature names
                feature_names = [f'x{i//3}_{i%3}' for i in indices]
                
                axes[1, 1].barh(range(len(indices)), importances[indices])
                axes[1, 1].set_yticks(range(len(indices)))
                axes[1, 1].set_yticklabels(feature_names)
                axes[1, 1].set_xlabel('Importance')
                axes[1, 1].set_title('Top 20 Feature Importances')
        
        plt.tight_layout()
        plt.savefig('models/training_analysis.png', dpi=100)
        plt.show()
    
    def save_models(self):
        """Save all trained models"""
        os.makedirs('models', exist_ok=True)
        
        for name, model in self.models.items():
            if 'cnn' in name:
                # Save Keras model
                model.save(f'models/{name}_model.h5')
            else:
                # Save sklearn model
                with open(f'models/{name}_model.pkl', 'wb') as f:
                    pickle.dump(model, f)
        
        # Save scalers and encoders
        with open('models/scalers.pkl', 'wb') as f:
            pickle.dump(self.scalers, f)
        
        with open('models/label_encoders.pkl', 'wb') as f:
            pickle.dump(self.label_encoders, f)
        
        print("\n💾 Models saved to 'models/' directory")
    
    def run_training_pipeline(self):
        """Complete training pipeline"""
        print("=" * 50)
        print("ASL CLASSIFIER TRAINING PIPELINE")
        print("=" * 50)
        
        # Load alphabet data
        X_alphabet, y_alphabet = self.load_data('alphabet')
        
        if X_alphabet is not None:
            # Train traditional classifiers
            results = self.train_traditional_classifiers(X_alphabet, y_alphabet)
            
            # Train CNN
            history, cnn_model = self.train_cnn_model(X_alphabet, y_alphabet)
            
            # Visualize
            self.visualize_results(results, history)
            
            # Save models
            self.save_models()

if __name__ == "__main__":
    trainer = ASLClassifier()
    trainer.run_training_pipeline()
