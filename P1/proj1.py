import io
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="SVD Image Compression", page_icon="🖼️", layout="wide")


def compress_svd(image_array, k):
    compressed_channels = []
    for i in range(3):
        u, s, vt = np.linalg.svd(image_array[:, :, i], full_matrices=False)
        compressed_channel = u[:, :k] @ np.diag(s[:k]) @ vt[:k, :]
        compressed_channels.append(compressed_channel)

    compressed_image = np.stack(compressed_channels, axis=2)
    return np.clip(compressed_image, 0, 255).astype(np.uint8)


def calculate_compression_ratio(height, width, k):
    original_storage = height * width
    compressed_storage = k * (height + width + 1)
    return compressed_storage / original_storage


def image_to_bytes(image_array, image_format="JPEG", quality=80):
    image = Image.fromarray(image_array)
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, quality=quality, optimize=True)
    buffer.seek(0)
    return buffer


def format_file_size(size_in_bytes):
    if size_in_bytes < 1024:
        return f"{size_in_bytes} B"
    if size_in_bytes < 1024 * 1024:
        return f"{size_in_bytes / 1024:.2f} KB"
    return f"{size_in_bytes / (1024 * 1024):.2f} MB"


st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .subtitle {
        color: #666;
        margin-bottom: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">SVD Image Compression App</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload an image, choose the number of components or a compression percentage, and download the compressed result.</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    original_file_bytes = uploaded_file.getvalue()
    original_file_size = len(original_file_bytes)

    image = Image.open(uploaded_file).convert("RGB")


    if max(image.size) > 1200:
        image.thumbnail((1200, 1200))

    img_array = np.array(image)
    height, width = img_array.shape[:2]
    max_k = min(height, width)

    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("Settings")
        option = st.radio(
            "Choose compression mode",
            ("Number of components (k)", "Compression percentage"),
        )

        if option == "Number of components (k)":
            default_k = min(50, max_k)
            k = st.slider("Select k", min_value=1, max_value=max_k, value=default_k)
        else:
            percentage = st.slider("Select percentage", min_value=1, max_value=100, value=20)
            k = max(1, int((percentage / 100) * max_k))
            st.info(f"Equivalent number of components: {k}")

        compress_button = st.button("Compress Image", width="stretch")

    with right_col:
        st.subheader("Image Information")
        col1, col2, col3 = st.columns(3)
        col1.metric("Width", width)
        col2.metric("Height", height)
        col3.metric("Max k", max_k)

        st.metric("Original File Size", format_file_size(original_file_size))

    st.subheader("Original Image")
    st.image(image, width="stretch")

    if compress_button:
        with st.spinner("Compressing image..."):
            compressed_img = compress_svd(img_array, k)
            ratio = calculate_compression_ratio(height, width, k)


            download_buffer = image_to_bytes(
                compressed_img,
                image_format="JPEG",
                quality=80,
            )
            compressed_file_size = len(download_buffer.getvalue())

            if compressed_file_size > 0:
                size_factor = original_file_size / compressed_file_size
            else:
                size_factor = 0

        st.subheader("Compressed Image")
        st.image(compressed_img, width="stretch")

        col1, col2, col3 = st.columns(3)
        col1.metric("Selected k", k)
        col2.metric("Theoretical Ratio", f"{ratio:.2f}")
        col3.metric("Estimated Savings", f"{(1 - ratio) * 100:.2f}%")

        col4, col5 = st.columns(2)
        col4.metric("Before Compression", format_file_size(original_file_size))
        col5.metric("After Compression", format_file_size(compressed_file_size))

        if compressed_file_size < original_file_size:
            st.success(f"Output file is about {size_factor:.2f}x smaller.")
        elif compressed_file_size > original_file_size:
            st.warning("Output file is larger than the original. Try a smaller k value.")
        else:
            st.info("Output file size is nearly the same as the original.")

        st.download_button(
            label="Download Compressed Image",
            data=download_buffer,
            file_name="compressed_image.jpg",
            mime="image/jpeg",
            width="stretch",
        )

