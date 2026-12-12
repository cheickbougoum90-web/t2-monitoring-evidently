import numpy as np, pandas as pd, torch, joblib
from datasets import load_dataset
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import models

torch.set_num_threads(4)
rng = np.random.default_rng(1)
ds = load_dataset("AI-Lab-Makerere/beans")
net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
net.fc = torch.nn.Identity(); net.eval()
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
pca = joblib.load("pca.joblib"); clf = joblib.load("clf.joblib")

def bruit(s):
    def f(img):
        a = np.asarray(img, dtype=np.float32) + rng.normal(0, s, (224, 224, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return f

CAS = [("lumiere", 0.85, lambda im: ImageEnhance.Brightness(im).enhance(0.85)),
       ("bruit", 15, bruit(15)),
       ("flou", 1, lambda im: im.filter(ImageFilter.GaussianBlur(1))),
       ("combine", 3, lambda im: ImageEnhance.Brightness(im.filter(ImageFilter.GaussianBlur(3))).enhance(0.6))]

def meta(img):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return g.mean(), g.std(), lap.var()

dfs = []
for cond, niv, fn in CAS:
    print("extraction :", cond, niv, flush=True)
    rows, tens = [], []
    for ex in ds["test"]:
        img = fn(ex["image"].convert("RGB").resize((224, 224)))
        l, c, n = meta(img)
        rows.append({"label": ex["labels"], "luminosite": l, "contraste": c, "nettete": n})
        a = (np.asarray(img, dtype=np.float32) / 255 - mean) / std
        tens.append(torch.from_numpy(a.transpose(2, 0, 1)))
    with torch.no_grad():
        emb = np.vstack([net(torch.stack(tens[i:i + 32])).numpy() for i in range(0, len(tens), 32)])
    d = pd.DataFrame(rows)
    for i, col in enumerate(pca.transform(emb).T):
        d[f"pca_{i}"] = col
    d["pred"] = clf.predict(emb)
    d["condition"], d["niveau"] = cond, niv
    dfs.append(d)
pd.concat(dfs, ignore_index=True).to_csv("features_nouveaux.csv", index=False)
print("OK : features_nouveaux.csv")
