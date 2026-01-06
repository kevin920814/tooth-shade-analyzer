import streamlit as st
import cv2
import numpy as np

st.set_page_config(page_title="Tooth Shade Analyzer", layout="centered")

# =========================
# Shade Library（示意用）
# 你之後可以換成更完整的 VITA/廠牌資料表
# =========================
SHADE_LIBRARY = {
    "A1": np.array([78.0, -1.0, 12.0], dtype=np.float32),
    "A2": np.array([74.0,  0.0, 14.0], dtype=np.float32),
    "A3": np.array([70.0,  1.0, 17.0], dtype=np.float32),
    "B1": np.array([80.0, -2.0, 10.0], dtype=np.float32),
    "B2": np.array([76.0, -1.0, 12.5], dtype=np.float32),
    "C1": np.array([75.0,  0.5, 11.0], dtype=np.float32),
    "C2": np.array([71.5,  1.5, 13.0], dtype=np.float32),
    "D2": np.array([73.0,  0.0, 15.5], dtype=np.float32),
}

# =========================
# 小工具：色差 & 解釋
# =========================
def delta_e_76(lab1: np.ndarray, lab2: np.ndarray) -> float:
    return float(np.linalg.norm(lab1 - lab2))

def interpret_deltaE(de: float):
    # 這是「照片 + 無色卡」的現實版分級（MVP 比較合理）
    if de < 3:
        return "非常接近 ✅（幾乎看不出差異）", "good"
    elif de < 6:
        return "接近 👍（多數情境可接受）", "good"
    elif de < 10:
        return "普通 😅（看得出差異，建議再拍/校色）", "warn"
    elif de < 15:
        return "偏大 ⚠️（可能受光源/白平衡影響）", "warn"
    else:
        return "不太可靠 ❗（建議重拍或加色卡校正）", "bad"

def interpret_lab(lab: np.ndarray):
    L, a, b = lab

    # 亮度
    if L >= 80:
        light = "很亮 / 偏白"
    elif L >= 72:
        light = "偏亮"
    elif L >= 65:
        light = "中等亮度"
    else:
        light = "偏暗"

    # 冷暖（a*）
    if a <= -3:
        tone = "偏冷（帶點綠感）"
    elif a >= 3:
        tone = "偏暖（帶點紅感）"
    else:
        tone = "冷暖中性"

    # 黃度（b*）
    if b >= 12:
        yellow = "偏黃（暖黃感明顯）"
    elif b >= 6:
        yellow = "微偏黃"
    elif b >= 0:
        yellow = "黃度很低（偏白感）"
    else:
        yellow = "可能偏藍（常見於白平衡偏冷/光源偏冷）"

    return light, tone, yellow

def quality_checks(bgr: np.ndarray):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    over = float((gray > 245).mean())
    under = float((gray < 20).mean())

    notes = []
    if over > 0.08:
        notes.append("照片可能過曝（太亮），反光會讓比色偏差。")
    if under > 0.10:
        notes.append("照片可能太暗，會影響比色準度。")
    h, w = bgr.shape[:2]
    if h < 400 or w < 400:
        notes.append("解析度偏低，建議使用更清晰照片。")
    return notes

# =========================
# 影像處理：白平衡 + 牙齒遮罩（MVP）
# =========================
def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
    img = bgr.astype(np.float32)
    mean_b = img[:, :, 0].mean() + 1e-6
    mean_g = img[:, :, 1].mean() + 1e-6
    mean_r = img[:, :, 2].mean() + 1e-6
    mean_gray = (mean_b + mean_g + mean_r) / 3.0

    img[:, :, 0] *= (mean_gray / mean_b)
    img[:, :, 1] *= (mean_gray / mean_g)
    img[:, :, 2] *= (mean_gray / mean_r)
    return np.clip(img, 0, 255).astype(np.uint8)

def detect_tooth_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    # 牙齒常見特徵：亮、飽和度低（但會受光源影響）
    mask = ((V > 170) & (S < 90)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    return mask

def remove_specular(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    highlight = (gray > 245).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    highlight = cv2.dilate(highlight, kernel, iterations=1)

    cleaned = mask.copy()
    cleaned[highlight > 0] = 0
    return cleaned

def compute_mean_lab(bgr: np.ndarray, mask: np.ndarray):
    if mask.sum() < 5000:
        return None
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    vals = lab[mask > 0]
    if vals.size == 0:
        return None

    mean = vals.mean(axis=0)
    L = (mean[0] / 255.0) * 100.0
    a = mean[1] - 128.0
    b = mean[2] - 128.0
    return np.array([L, a, b], dtype=np.float32)

def overlay_mask(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = bgr.copy()
    green = np.zeros_like(bgr)
    green[:, :, 1] = 255
    alpha = 0.35
    m = mask > 0
    overlay[m] = (overlay[m] * (1 - alpha) + green[m] * alpha).astype(np.uint8)
    return overlay

# =========================
# UI
# =========================
st.title("🦷 Tooth Shade Analyzer（MVP）")
st.caption("上傳牙齒照片 → 自動抓牙齒區域 → 計算平均 LAB → 比對 Shade（Top-3）。")

with st.expander("拍攝建議（會大幅影響準度）", expanded=False):
    st.write(
        "- 牙齒盡量佔畫面中間、距離不要太遠\n"
        "- 避免強閃光直打（反光白點會影響比色）\n"
        "- 光線均勻、不要太暗或過曝\n"
        "- 若能讓色卡/灰卡/shade tab 一起入鏡，準度會大幅提升"
    )

file = st.file_uploader("📤 上傳牙齒照片（jpg/png/jpeg）", type=["jpg", "png", "jpeg"])

if not file:
    st.info("請先上傳一張牙齒照片。")
    st.stop()

img_bytes = np.frombuffer(file.read(), np.uint8)
bgr = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
if bgr is None:
    st.error("讀取圖片失敗，請換一張檔案。")
    st.stop()

# 顯示原圖（BGR -> RGB）
st.subheader("1) 原始圖片")
st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

# 品質提示
notes = quality_checks(bgr)
if notes:
    st.warning("⚠️ 影像品質提醒：\n- " + "\n- ".join(notes))

# 分析流程
bgr_wb = gray_world_white_balance(bgr)
mask = detect_tooth_mask(bgr_wb)
mask = remove_specular(bgr_wb, mask)
lab = compute_mean_lab(bgr_wb, mask)

st.subheader("2) 偵測到的牙齒區域（綠色遮罩）")
if lab is None:
    st.error("偵測不到足夠的牙齒區域（可能太暗/太遠/遮住/過曝）。建議換角度或重新拍。")
    st.image(cv2.cvtColor(overlay_mask(bgr, mask), cv2.COLOR_BGR2RGB), use_container_width=True)
    st.stop()

st.image(cv2.cvtColor(overlay_mask(bgr, mask), cv2.COLOR_BGR2RGB), use_container_width=True)

# Shade matching
results = []
for name, ref in SHADE_LIBRARY.items():
    d = delta_e_76(lab, ref)
    results.append((name, d))
results.sort(key=lambda x: x[1])

best_shade, best_de = results[0]
msg, level = interpret_deltaE(best_de)

st.subheader("3) 比色結果（更好理解版）")
st.markdown(f"## ✅ 最可能色號：**{best_shade}**")
if level == "good":
    st.success(f"{msg}（ΔE = {best_de:.2f}）")
elif level == "warn":
    st.warning(f"{msg}（ΔE = {best_de:.2f}）")
else:
    st.error(f"{msg}（ΔE = {best_de:.2f}）")

# Top-3 table
st.markdown("### 🎨 候選 Top 3（由近到遠）")
st.table({
    "Shade": [r[0] for r in results[:3]],
    "ΔE（越小越接近）": [round(r[1], 2) for r in results[:3]],
    "解讀": [interpret_deltaE(r[1])[0] for r in results[:3]],
})

# LAB human explanation
st.markdown("### 📌 牙齒顏色特徵（用人話說）")
light, tone, yellow = interpret_lab(lab)
st.write(f"- **亮度**：{light}（L* = {lab[0]:.2f}）")
st.write(f"- **冷暖**：{tone}（a* = {lab[1]:.2f}）")
st.write(f"- **黃度**：{yellow}（b* = {lab[2]:.2f}）")

# A simple “confidence bar” (heuristic)
st.markdown("### 📊 可信度（簡單估計）")
# 用 ΔE 當作反向信心分數的簡單示意（非嚴格統計）
confidence = float(np.clip(1.0 - (best_de / 20.0), 0.0, 1.0))
st.progress(confidence)
st.caption(f"信心值（示意）：{confidence*100:.0f}%   ｜ 提醒：這是 MVP，未加色卡校正時信心可能偏保守。")

st.divider()
st.caption("提示：如果你要更像商用品質，下一步通常是加入「色卡/灰卡校色」＋「ΔE2000」＋「分區比色（切 3 區）」")
