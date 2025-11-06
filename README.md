# OCT Eye Disease Classification with EfficientNetB0

This project is a deep learning-based classifier that detects eye diseases using **Optical Coherence Tomography (OCT)** images. Built with TensorFlow and EfficientNetB0, the model hits solid accuracy and is export-ready for TFLite, TFJS, and mobile use.

## Features

- Trained with `EfficientNetB0` + data augmentation
- Achieves 85–95% accuracy (depending on dataset balance)
- Exports to:
  - `SavedModel` (TensorFlow Serving)
  - `.tflite` (TensorFlow Lite)
  - `.json` (TensorFlow Javascript)
  - `.keras` (for resuming training)
- EarlyStopping & Checkpoint callbacks for best model saving
- Visual predictions on sample test images

## Dataset

OCT retina dataset with labeled classes:
- CNV (Choroidal Neovascularization)
- DME (Diabetic Macular Edema)
- DRUSEN
- NORMAL

 **Note:** Dataset should be organized in the following format:

dataset/ ├── CNV/ 
         ├── DME/ 
         ├── DRUSEN/ 
         └── NORMAL/


## Model Architecture

- Preprocessing via `tf.keras.preprocessing`
- Feature extractor: `EfficientNetB0` (imagenet weights)
- Added global average pooling, dense layers, and softmax output
- Optimized with Adam + sparse categorical crossentropy

##  Training

```python
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=[checkpoint_cb, earlystop_cb]
)
```

Uses ModelCheckpoint and EarlyStopping to avoid overfitting and retain best performance.

## Evaluation & Inference
Run predictions and visualize them like this:

```python
for images, labels in test_ds.take(1):
    predictions = model.predict(images)
    ...
```
You can also run the model on external images by preprocessing them using:

```python
img = tf.keras.preprocessing.image.load_img("image.jpg", target_size=(224, 224))
img_array = tf.keras.preprocessing.image.img_to_array(img)
```

# Export

## SavedModel
```python
model.save("oct_model.keras")
model.export("oct_model_savedmodel")
```
## TensorFlow Lite
```python
converter = tf.lite.TFLiteConverter.from_saved_model("oct_model_savedmodel")
tflite_model = converter.convert()
with open("oct_model.tflite", "wb") as f:
    f.write(tflite_model)
```
## TensorFlow Javascript
```python
converter = tf.lite.TFLiteConverter.from_saved_model("/kaggle/working/oct_model_savedmodel")
converter.experimental_new_converter = True 
converter.optimizations = []

tflite_model = converter.convert()

with open("oct_model.tflite", "wb") as f:
    f.write(tflite_model)

```
🔧 Requirements
Install dependencies with:
```bash
pip install -r requirements.txt
```