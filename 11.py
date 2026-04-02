from sionna.rt import load_scene
import sionna
import numpy as np

scene = load_scene(sionna.rt.scene.munich, merge_shapes=False)

print(f"總物件數：{len(scene.objects)}")
print()
print("包含原點 (0,0,0) 的物件：")
print(f"{'物件名稱':<50} {'x中心':>8} {'y中心':>8} {'x範圍':>22} {'y範圍':>22}")
print("-" * 110)

candidates = []
for name, obj in scene.objects.items():
    v = obj.mi_mesh.vertex_positions_buffer().numpy().reshape(-1, 3)
    xmin, xmax = float(v[:,0].min()), float(v[:,0].max())
    ymin, ymax = float(v[:,1].min()), float(v[:,1].max())
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    size = (xmax - xmin) * (ymax - ymin)
    
    if (xmin <= 0 <= xmax) and (ymin <= 0 <= ymax):
        candidates.append((size, name, cx, cy, xmin, xmax, ymin, ymax))

# 按面積排序（小的更精確）
candidates.sort()
for size, name, cx, cy, xmin, xmax, ymin, ymax in candidates:
    print(f"{name:<50} {cx:>8.1f} {cy:>8.1f} "
          f"[{xmin:>7.1f},{xmax:>7.1f}]  [{ymin:>7.1f},{ymax:>7.1f}]")

print()
# 最小的包含原點的物件，最可能就是原點所在建築
if candidates:
    _, best_name, cx, cy, *_ = candidates[0]
    print(f"最可能的原點所在建築：{best_name}")
    print(f"其幾何中心在：({cx:.1f}, {cy:.1f})")
    
    # 換算 GPS（以場景原點為基準，但現在方向要重新確認）
    # 先輸出原始資料，不急著換算