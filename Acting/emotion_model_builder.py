import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
import os

def create_emotion_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Create a CNN model for emotion recognition
    
    Args:
        input_shape: Input image shape
        num_classes: Number of emotion classes
        
    Returns:
        model: Compiled Keras model
    """
    model = Sequential([
        Conv2D(32, kernel_size=3, activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        Conv2D(64, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=2),
        Dropout(0.25),
        
        Conv2D(128, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=2),
        Dropout(0.25),
        
        Conv2D(256, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(256, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=2),
        Dropout(0.25),
        
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def save_model(model, model_path):
    """Save model in H5 format with JSON architecture"""
    # Save weights
    model.save_weights(model_path)
    
    # Save architecture as JSON
    json_path = model_path.replace('.h5', '.json')
    model_json = model.to_json()
    with open(json_path, 'w') as json_file:
        json_file.write(model_json)
    
    print(f"Model saved: {model_path} and {json_path}")

def load_pretrained_model(model_path):
    """
    Load pre-trained emotion model
    
    Args:
        model_path: Path to model file
        
    Returns:
        model: Loaded Keras model
    """
    try:
        json_path = model_path.replace('.h5', '.json')
        with open(json_path, 'r') as json_file:
            model_json = json_file.read()
        
        model = tf.keras.models.model_from_json(model_json)
        model.load_weights(model_path)
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"Model loaded from {model_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# Example training function (if you have a dataset)
def train_emotion_model(train_dir, val_dir, epochs=50, model_path='emotion_model.h5'):
    """
    Train emotion recognition model
    
    Args:
        train_dir: Path to training data directory
        val_dir: Path to validation data directory
        epochs: Number of training epochs
        model_path: Path to save the model
    """
    if not os.path.exists(train_dir):
        print(f"Training directory not found: {train_dir}")
        return
    
    # Create model
    model = create_emotion_model(input_shape=(48, 48, 1), num_classes=7)
    
    # Data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load data
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(48, 48),
        color_mode='grayscale',
        batch_size=64,
        class_mode='categorical'
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(48, 48),
        color_mode='grayscale',
        batch_size=64,
        class_mode='categorical'
    )
    
    # Train model
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        verbose=1
    )
    
    # Save model
    save_model(model, model_path)
    
    return model, history
