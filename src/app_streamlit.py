"""
Streamlit 网页演示。

运行：
streamlit run src/app_streamlit.py
"""

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_trained_model, predict_image
from src.utils import get_device


st.set_page_config(page_title="花卉识别系统", page_icon="🌸", layout="centered")
st.title("🌸 花卉识别系统")
st.write("上传一张花卉图片，系统会输出预测类别和置信度。")

ckpt_path = st.sidebar.text_input("模型路径", value=str(PROJECT_ROOT / "outputs" / "best_model.pth"))
device_arg = st.sidebar.selectbox("运行设备", ["auto", "cuda", "cpu"], index=0)
topk = st.sidebar.slider("Top-k 数量", min_value=1, max_value=5, value=3)

uploaded_file = st.file_uploader("上传图片", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded_file is None:
    st.info("请先上传一张图片。")
else:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="上传图片", use_container_width=True)

    temp_dir = PROJECT_ROOT / "outputs" / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / uploaded_file.name
    image.save(temp_path)

    if not Path(ckpt_path).exists():
        st.error(f"模型文件不存在：{ckpt_path}。请先训练模型。")
    else:
        try:
            device = get_device(device_arg)
            model, idx_to_class, img_size = load_trained_model(ckpt_path, device)
            results = predict_image(model, temp_path, idx_to_class, img_size, device, topk)

            st.subheader("预测结果")
            st.success(f"预测类别：{results[0]['class_name']}，置信度：{results[0]['prob']:.4f}")

            for r in results:
                st.write(f"{r['class_name']}: {r['prob']:.4f}")
                st.progress(float(r["prob"]))
        except Exception as e:
            st.exception(e)
