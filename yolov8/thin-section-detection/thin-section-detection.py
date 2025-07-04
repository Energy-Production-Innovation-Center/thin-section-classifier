from ultralytics import YOLO

# Load a model
model = YOLO('yolov8.yaml') # Train a model from scratch
# model = YOLO('yolov8n.pt') # load a pretrained model

trained = model.train(
    data='config.yaml', 
    epochs=150,
    device=0,
    
) # Train the model
