import io, os, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, requests
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

D = Path(os.environ.get('AFFECTAR_DATA', Path.home()/'job'/'data'))
mpath = D/'face_landmarker.task'
if not mpath.exists():
    mpath.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', timeout=120)
    r.raise_for_status(); mpath.write_bytes(r.content)
print('mp', mp.__version__, 'model', mpath.stat().st_size)
opts = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=str(mpath)), output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1, running_mode=vision.RunningMode.IMAGE)
lm = vision.FaceLandmarker.create_from_options(opts)
t = pq.read_table(D/'rafdb'/'test.parquet')
img = Image.open(io.BytesIO(t['image'][0]['bytes'].as_py())).convert('RGB')
arr = np.asarray(img, dtype=np.uint8)
res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
cats = res.face_blendshapes[0]
print('n_cats', len(cats))
print('names', [c.category_name for c in cats])
print('scores', [round(c.score, 2) for c in cats[:10]])
print('matrix shape', np.asarray(res.facial_transformation_matrixes[0]).shape)
