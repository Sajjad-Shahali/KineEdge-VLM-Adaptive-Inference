"""One real request per image path given on the command line; prints the validated result."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
from kineedge import vlm

model = vlm.find_model(); print("model", model)
for p in sys.argv[1:]:
    print(Path(p).name, json.dumps(vlm.classify(cv2.imread(p), "left", model, timeout=90)))
