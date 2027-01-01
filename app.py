
import streamlit as st
import pytesseract
from PIL import Image, ImageOps, ImageFilter
from pathlib import Path

# -------------------------------
# 1. Page configuration
# -------------------------------

st.set_page_config(
    page_title="OCR Text Extraction",
    page_icon="📄",
    layout="wide"
)

# -------------------------------
# 2. Tesseract configuration
# -------------------------------

TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
]

tesseract_path = next(
    (path for path in TESSERACT_PATHS if Path(path).is_file()),
    None
)

if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path

# -------------------------------
# 3. Application heading
# -------------------------------

st.title("📄 OCR Text Extraction System")

st.write(
    "Upload a document image and extract its text "
    "using Optical Character Recognition (OCR)."
)

st.divider()

# -------------------------------
# 4. Check Tesseract
# -------------------------------

if not tesseract_path:
    st.error(
        "Tesseract OCR was not found. "
        "Please install it and check its installation path."
    )
    st.info(
        "Expected location: "
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    st.stop()

try:
    tesseract_version = pytesseract.get_tesseract_version()
    st.success(f"Tesseract is ready (version {tesseract_version})")
except Exception as error:
    st.error(f"Unable to start Tesseract: {error}")
    st.stop()

# -------------------------------
# 5. Image upload
# -------------------------------

st.subheader("Upload your image")

uploaded_file = st.file_uploader(
    "Choose a document image",
    type=["png", "jpg", "jpeg"],
    help="Upload a clear image containing readable text."
)

# -------------------------------
# 6. OCR processing
# -------------------------------

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.subheader("Uploaded document")

        left, right = st.columns(2)

        with left:
            st.image(
                image,
                caption="Original image",
                use_container_width=True
            )

        with right:
            st.subheader("Image information")
            st.write(f"**Filename:** {uploaded_file.name}")
            st.write(f"**Width:** {image.width} pixels")
            st.write(f"**Height:** {image.height} pixels")
            st.write(f"**Format:** {uploaded_file.type}")

        st.divider()

        # -------------------------------
        # 7. Image preprocessing
        # -------------------------------

        st.subheader("Image preprocessing")

        grayscale = ImageOps.grayscale(image)
        processed_image = ImageOps.autocontrast(grayscale)

        enhance = st.checkbox(
            "Apply basic image enhancement",
            value=False
        )

        if enhance:
            processed_image = processed_image.filter(
                ImageFilter.SHARPEN
            )
            st.image(
                processed_image,
                caption="Enhanced grayscale image",
                width=450
            )
            ocr_image = processed_image
        else:
            ocr_image = image

        # -------------------------------
        # 8. OCR language
        # -------------------------------

        language = st.selectbox(
            "Select OCR language",
            options=["eng"],
            format_func=lambda x: "English"
        )

        # -------------------------------
        # 9. Extract text
        # -------------------------------

        if st.button("Extract Text", type="primary"):

            with st.spinner("Extracting text from image..."):

                extracted_text = pytesseract.image_to_string(
                    ocr_image,
                    lang=language
                )

            st.session_state["extracted_text"] = extracted_text

            st.success("Text extraction completed!")

        # -------------------------------
        # 10. Display extracted text
        # -------------------------------

        if "extracted_text" in st.session_state:

            extracted_text = st.session_state["extracted_text"]

            st.subheader("Extracted Text")

            if extracted_text.strip():

                st.text_area(
                    "You can select and edit the extracted text:",
                    value=extracted_text,
                    height=300,
                    key="editable_text"
                )

                final_text = st.session_state["editable_text"]

                st.download_button(
                    label="Download Text File",
                    data=final_text,
                    file_name="extracted_text.txt",
                    mime="text/plain"
                )

                st.write(
                    f"**Characters extracted:** {len(final_text)}"
                )

            else:
                st.warning(
                    "No text was detected. Try a clearer image."
                )

    except pytesseract.TesseractNotFoundError:
        st.error(
            "Tesseract could not be located. "
            "Check the installation path."
        )

    except Exception as error:
        st.error(f"An error occurred: {error}")

else:
    st.info("Please upload a PNG, JPG or JPEG image to begin.")
