import numpy as np, pandas as pd, torch, joblib
from datasets import load_dataset
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.decomposition import PCA
from torchvision import models

torch.set_num_threads(4)
rng = np.random.default_rng(0)
ds = load_dataset("AI-Lab-Makerere/beans")

weights = models.ResNet18_Weights.DEFAULT
net = models.resnet18(weights=weights)
net.fc = torch.nn.Identity()
net.eval()
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def perturber(img, kind, level):
    if kind == "lumiere" and level != 1.0:
        return ImageEnhance.Brightness(img).enhance(level)
    if kind == "flou" and level > 0:
        return img.filter(ImageFilter.GaussianBlur(level))
    if kind == "bruit" and level > 0:
        a = np.asarray(img, dtype=np.float32) + rng.normal(0, level, (224, 224, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return img

def meta(img):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return g.mean(), g.std(), lap.var()

def extraire(split, kind="aucune", level=0):
    rows, tens = [], []
    for ex in ds[split]:
        img = ex["image"].convert("RGB").resize((224, 224))
        img = perturber(img, kind, level)
        l, c, n = meta(img)
        rows.append({"label": ex["labels"], "luminosite": l, "contraste": c, "nettete": n})
        a = (np.asarray(img, dtype=np.float32) / 255 - mean) / std
        tens.append(torch.from_numpy(a.transpose(2, 0, 1)))
    embs = []
    with torch.no_grad():
        for i in range(0, len(tens), 32):
            embs.append(net(torch.stack(tens[i:i + 32])).numpy())
    df = pd.DataFrame(rows)
    df["split"], df["condition"], df["niveau"] = split, kind, level
    return df, np.vstack(embs)

jeux = [("train", "aucune", 0)]
jeux += [("test", "aucune", 0)]
jeux += [("test", "lumiere", f) for f in (0.7, 0.5, 0.3)]
jeux += [("test", "flou", r) for r in (2, 4, 8)]
jeux += [("test", "bruit", s) for s in (10, 25, 50)]

dfs, embs = [], []
for split, kind, level in jeux:
    print("extraction :", split, kind, level, flush=True)
    d, e = extraire(split, kind, level)
    dfs.append(d); embs.append(e)

df = pd.concat(dfs, ignore_index=True)
emb = np.vstack(embs)
pca = PCA(n_components=5, random_state=0).fit(emb[(df.split == "train").values])
for i, col in enumerate(pca.transform(emb).T):
    df[f"pca_{i}"] = col
df.to_csv("features.csv", index=False)
np.save("embeddings.npy", emb)
joblib.dump(pca, "pca.joblib")
print(df.groupby(["condition", "niveau"])[["luminosite", "contraste", "nettete", "pca_0"]].mean().round(2))
