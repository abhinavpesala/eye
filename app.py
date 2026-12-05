
# ============================================================
# app.py
# AI EYE IMAGE ANALYSIS
# GRADIO WEB APPLICATION
# ============================================================

import os
import gradio as gr

from inference import run_inference


# ============================================================
# 1. IMAGE ANALYSIS FUNCTION
# ============================================================

def analyze_image(user_image):

    if user_image is None:

        return (
            None,
            None,
            {},
            "Please upload or capture an eye photograph."
        )

    try:

        # Run image preprocessing and checkpoint download.
        result = run_inference(user_image)

        # ----------------------------------------------------
        # ORIGINAL AND PROCESSED IMAGES
        # ----------------------------------------------------

        original_image = result["original_image"]

        processed_image = result["processed_image"]

        # ----------------------------------------------------
        # STRUCTURED ANALYSIS REPORT
        # ----------------------------------------------------

        report = {
            "Eye region detected": result["eye_detected"],

            "Eye detection status": result["crop_status"],

            "Detected eye coordinates": result.get(
                "eye_boxes", []
            ),

            "Image quality": result["quality"],

            "Checkpoint downloaded": bool(
                result.get("checkpoint_path")
            ),

            "Prediction status": result["prediction_status"],

            "Clinical diopter estimate": None
        }

        # ----------------------------------------------------
        # PROCESSING STATUS
        # ----------------------------------------------------

        status = """
## Image processing completed

Your photograph has passed the current image preprocessing
and quality checks.

### Processing information

- Eye region detection: Completed
- Image standardization: Completed
- Image quality assessment: Completed
- Hugging Face checkpoint download: Completed

### Model prediction

The trained neural network inference is not yet connected.

### Clinical result

Clinical astigmatism measurement in cylinder power,
axis or diopters is not currently available.

**Note:** This application currently performs image
preprocessing and morphology research, not a clinically
validated astigmatism diagnosis.
"""

        return (
            original_image,
            processed_image,
            report,
            status
        )

    except Exception as error:

        print("IMAGE ANALYSIS ERROR:", str(error))

        return (
            None,
            None,
            {
                "Analysis status": "Failed",
                "Error": str(error)
            },
            (
                "## Image analysis failed\n\n"
                f"**Error:** {error}\n\n"
                "Please check the input photograph, "
                "image processing and model repository settings."
            )
        )


# ============================================================
# 2. CLEAR FUNCTION
# ============================================================

def clear_results():

    return (
        None,
        None,
        {},
        "Upload or capture an eye photograph to begin."
    )


# ============================================================
# 3. GRADIO APPLICATION INTERFACE
# ============================================================

with gr.Blocks(
    title="AI Eye Image Analysis",
    theme=gr.themes.Soft()
) as demo:

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    gr.Markdown(
        """
        # AI Eye Image Analysis

        ### Eye Photograph Processing and Morphology Research

        Upload a photograph of your eyes or capture an image
        directly using your device camera.

        This research application performs eye-region detection,
        image preprocessing and image quality assessment.
        """
    )

    # --------------------------------------------------------
    # INPUT AND IMAGE OUTPUT
    # --------------------------------------------------------

    with gr.Row():

        with gr.Column(scale=1):

            gr.Markdown("### Input Photograph")

            input_image = gr.Image(
                label="Upload / Capture Eye Photograph",
                sources=["upload", "webcam"],
                type="numpy",
                height=350
            )

            with gr.Row():

                analyze_button = gr.Button(
                    "Analyze Eye Image",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "Clear",
                    variant="secondary"
                )

        with gr.Column(scale=1):

            gr.Markdown("### Image Results")

            original_output = gr.Image(
                label="Original Photograph",
                interactive=False,
                height=250
            )

            processed_output = gr.Image(
                label="Preprocessed Eye Region",
                interactive=False,
                height=250
            )

    # --------------------------------------------------------
    # QUALITY REPORT
    # --------------------------------------------------------

    gr.Markdown("---")

    gr.Markdown(
        "## Image Quality and Processing Report"
    )

    quality_output = gr.JSON(
        label="Analysis Report"
    )

    # --------------------------------------------------------
    # STATUS OUTPUT
    # --------------------------------------------------------

    gr.Markdown("## Analysis Status")

    status_output = gr.Markdown(
        "Upload or capture an eye photograph to begin."
    )

    # --------------------------------------------------------
    # BUTTON EVENTS
    # --------------------------------------------------------

    analyze_button.click(
        fn=analyze_image,
        inputs=[input_image],
        outputs=[
            original_output,
            processed_output,
            quality_output,
            status_output
        ]
    )

    clear_button.click(
        fn=clear_results,
        inputs=[],
        outputs=[
            input_image,
            original_output,
            processed_output,
            quality_output,
            status_output
        ]
    )

    # --------------------------------------------------------
    # RESEARCH DISCLAIMER
    # --------------------------------------------------------

    gr.Markdown(
        """
        ---

        ### Research Disclaimer

        This system is intended for eye-image preprocessing
        and morphology research.

        Image quality, eye-region detection and morphology
        features do not independently establish the presence
        or severity of astigmatism.

        This application does not currently provide clinically
        validated cylinder power, axis or diopter values.

        A clinically validated measurement system requires
        appropriate reference measurements and validation.
        """
    )


# ============================================================
# 4. APPLICATION LAUNCH
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(
            os.environ.get("PORT", 10000)
        )
    )
