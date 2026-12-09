# 把「边缘模糊 + 融入底色」烘焙进图片。用法：python3 bake_edges.py src out W H x0 bg L R T B
import sys
from PIL import Image, ImageFilter
import numpy as np
src, out, W, H, x0, bg = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sides = [float(v) for v in sys.argv[7:11]]  # 左右上下渐变宽度（占比）
im0 = Image.open(src).convert('RGB'); sh = im0.size[1]; sw = int(sh * W / H)
im = im0.crop((x0, 0, x0 + sw, sh)).resize((W * 2, H * 2), Image.LANCZOS)
w2, h2 = im.size
radii = [0, 4, 10, 18, 30, 46]
L = np.stack([np.asarray(im if r == 0 else im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) for r in radii])
def smooth(e0, e1, x):
    k = np.clip((x - e0) / (e1 - e0), 0, 1); return k * k * (3 - 2 * k)
xs = (np.arange(w2) + .5) / w2; ys = (np.arange(h2) + .5) / h2
X, Y = np.meshgrid(xs, ys)
BLUR = float(__import__('os').environ.get('BLUR_ZONE', '0.55'))  # 模糊区占渐变区的比例，只糊外圈，不糊主体
keep = np.ones_like(X); keepb = np.ones_like(X)
for d, wd in [(X, sides[0]), (1 - X, sides[1]), (Y, sides[2]), (1 - Y, sides[3])]:
    if wd > 0:
        keep *= smooth(0.0, wd, d)            # 边界处就是底色，往里平滑恢复（起点导数为 0，不出现起始边）
        keepb *= smooth(0.0, wd * BLUR, d)
a = 1 - keep
b = np.clip(1 - keepb, 0, 1) * (len(radii) - 1)
lo = np.floor(b).astype(int); hi = np.minimum(lo + 1, len(radii) - 1); t = (b - lo)[..., None]
iy, ix = np.indices(lo.shape)
img = L[lo, iy, ix] * (1 - t) + L[hi, iy, ix] * t
c = np.array([int(bg[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
m = (a ** 1.2)[..., None]
img = img * (1 - m) + c * m
Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out)
print("ok", out)
